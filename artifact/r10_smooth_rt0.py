#!/usr/bin/env python3
"""Fast smooth optimization of the exact RT0 lower certificate.

Any shared flux vector becomes a rigorous lower certificate after exact
cellwise lambda repair.  We therefore optimize a differentiable conservative
soft-min objective with PyTorch, then discard its floating objective and repair
all inequalities in Fraction arithmetic.  This avoids a highly degenerate
large epigraph LP while preserving exact validity.
"""
from __future__ import annotations

import math
from fractions import Fraction
from time import perf_counter

import numpy as np

from export_signed_release import exact_vertices
from run_city_intrinsic_adaptive import triangle_areas
from run_continuous_dual_city import mesh_edge_structure


def _exact_repair(vertices: np.ndarray, triangles: np.ndarray, cost_nodal: np.ndarray,
                  epsilon: float, flux_float: np.ndarray, interior, boundary, local_flux):
    outputs = cost_nodal.shape[1]
    e_count = len(interior)
    vfrac = exact_vertices(vertices)
    epsfrac = Fraction(str(epsilon))
    flat = np.asarray(flux_float, dtype=np.float64).reshape(e_count * outputs)
    flux = [Fraction.from_float(float(x)) for x in flat]
    cfrac = [[Fraction.from_float(float(value)) for value in row] for row in cost_nodal]
    area_frac: list[Fraction] = []
    repaired_lambda: list[Fraction] = []
    minimum_slack = None

    for ti, tri in enumerate(triangles):
        a, b, c = [vfrac[int(i)] for i in tri]
        orient = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if orient <= 0:
            raise RuntimeError("exact triangle orientation invalid")
        area = orient / 2
        area_frac.append(area)
        candidates: list[Fraction] = []
        for k in range(outputs):
            local_f: list[Fraction] = []
            for lv in range(3):
                edge_i, sign = local_flux[ti][lv]
                local_f.append(Fraction(0) if edge_i < 0 else sign * flux[edge_i * outputs + k])
            divergence = sum(local_f, Fraction(0)) / area
            for r in range(3):
                x = vfrac[int(tri[r])]
                px = Fraction(0); py = Fraction(0)
                for lv in range(3):
                    vi = vfrac[int(tri[lv])]
                    scale = local_f[lv] / (2 * area)
                    px += scale * (x[0] - vi[0])
                    py += scale * (x[1] - vi[1])
                candidates.append(cfrac[int(tri[r])][k] - divergence - epsfrac * (abs(px) + abs(py)))
        lam = min(candidates)
        repaired_lambda.append(lam)
        slack = min(candidate - lam for candidate in candidates)
        minimum_slack = slack if minimum_slack is None else min(minimum_slack, slack)

    lower = sum((area * lam for area, lam in zip(area_frac, repaired_lambda)), Fraction(0))
    return {
        "lower": lower,
        "minimum_exact_cone_slack": minimum_slack or Fraction(0),
        "flux": flux,
        "lambda": repaired_lambda,
        "area": area_frac,
        "interior_edges": interior,
        "boundary_edges": boundary,
    }


def solve_rt0_dual_smooth(vertices: np.ndarray, triangles: np.ndarray,
                          cost_nodal: np.ndarray, epsilon: float,
                          *, adam_steps: int = 600, lbfgs_steps: int = 120,
                          tau_schedule=(0.1, 0.03, 0.01), seed: int = 0,
                          initial_flux: np.ndarray | None = None):
    # Only candidate optimization needs PyTorch. Replay uses the helpers above.
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started = perf_counter()
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    cost_nodal = np.asarray(cost_nodal, dtype=np.float64)
    t_count = len(triangles)
    outputs = cost_nodal.shape[1]
    interior, boundary, local_flux = mesh_edge_structure(triangles)
    e_count = len(interior)

    edge_idx = np.full((t_count, 3), 0, dtype=np.int64)
    signs = np.zeros((t_count, 3), dtype=np.float64)
    for ti in range(t_count):
        for lv in range(3):
            ei, sign = local_flux[ti][lv]
            if ei >= 0:
                edge_idx[ti, lv] = ei
                signs[ti, lv] = sign
    areas = triangle_areas(vertices, triangles).astype(np.float64)
    basis = np.empty((t_count, 3, 3, 2), dtype=np.float64)
    for ti, tri in enumerate(triangles):
        area = areas[ti]
        for r in range(3):
            x = vertices[int(tri[r])]
            for lv in range(3):
                basis[ti, r, lv] = (x - vertices[int(tri[lv])]) / (2.0 * area)
    local_cost = cost_nodal[triangles]  # T,3,K

    device = torch.device("cpu")
    dtype = torch.float64
    idx_t = torch.as_tensor(edge_idx, dtype=torch.long, device=device)
    sign_t = torch.as_tensor(signs, dtype=dtype, device=device)
    area_t = torch.as_tensor(areas, dtype=dtype, device=device)
    basis_t = torch.as_tensor(basis, dtype=dtype, device=device)
    cost_t = torch.as_tensor(local_cost, dtype=dtype, device=device)

    if initial_flux is None:
        init = np.zeros((e_count, outputs), dtype=np.float64)
    else:
        init = np.asarray(initial_flux, dtype=np.float64).reshape(e_count, outputs)
    x = torch.nn.Parameter(torch.as_tensor(init, dtype=dtype, device=device).clone())

    history: list[dict[str, float]] = []

    def values(tau: float, delta: float):
        gathered = x[idx_t] * sign_t[:, :, None]  # T,3,K; boundary signs zero
        divergence = gathered.sum(dim=1) / area_t[:, None]
        psi = torch.einsum("tlk,trld->trkd", gathered, basis_t)
        smooth_l1 = torch.sqrt(psi.square() + delta * delta).sum(dim=-1)
        candidate = cost_t - divergence[:, None, :] - float(epsilon) * smooth_l1
        softmin = -tau * torch.logsumexp(-candidate.reshape(t_count, -1) / tau, dim=1)
        return (area_t * softmin).sum(), candidate

    # Scale a conservative initial step by geometry/cost magnitude.
    median_area = float(np.median(areas))
    cost_scale = max(float(np.median(np.abs(cost_nodal))), 1e-3)
    lr = max(1e-5, min(0.05, 0.02 * median_area * cost_scale))
    if adam_steps > 0:
        opt = torch.optim.Adam([x], lr=lr)
        tau0 = float(tau_schedule[0])
        for it in range(adam_steps):
            frac = it / max(1, adam_steps - 1)
            tau = tau0 * (0.2 ** frac)
            delta = max(1e-9, tau * 1e-3)
            opt.zero_grad(set_to_none=True)
            obj, _ = values(tau, delta)
            (-obj).backward()
            torch.nn.utils.clip_grad_norm_([x], max_norm=1e4)
            opt.step()
            if it in (0, adam_steps - 1) or (it + 1) % 100 == 0:
                history.append({"stage": 0, "iteration": it + 1, "tau": tau, "surrogate": float(obj.detach())})

    for stage, tau in enumerate(tau_schedule, 1):
        delta = max(1e-10, float(tau) * 1e-4)
        opt = torch.optim.LBFGS(
            [x], lr=1.0, max_iter=lbfgs_steps,
            tolerance_grad=1e-9, tolerance_change=1e-12,
            history_size=50, line_search_fn="strong_wolfe",
        )
        calls = 0
        def closure():
            nonlocal calls
            calls += 1
            opt.zero_grad(set_to_none=True)
            obj, _ = values(float(tau), delta)
            (-obj).backward()
            return -obj
        opt.step(closure)
        with torch.no_grad():
            obj, _ = values(float(tau), delta)
        history.append({"stage": stage, "iterations": calls, "tau": float(tau), "surrogate": float(obj)})

    flux_float = x.detach().cpu().numpy()
    repair_started = perf_counter()
    cert = _exact_repair(vertices, triangles, cost_nodal, epsilon, flux_float,
                         interior, boundary, local_flux)
    repair_seconds = perf_counter() - repair_started
    return {
        "certificate": cert,
        "floating_surrogate": history[-1]["surrogate"] if history else math.nan,
        "exact_lower": float(cert["lower"]),
        "variables": e_count * outputs + t_count,
        "implicit_inequalities": t_count * outputs * 3 * 4,
        "interior_edges": e_count,
        "boundary_edges": len(boundary),
        "solve_seconds": perf_counter() - started - repair_seconds,
        "repair_seconds": repair_seconds,
        "total_seconds": perf_counter() - started,
        "history": history,
        "flux_float": flux_float,
        "optimizer": "Adam plus L-BFGS on conservative smooth soft-min; exact Fraction repair determines the certificate",
    }


def prolong_rt0_one_red(coarse_vertices: np.ndarray, coarse_triangles: np.ndarray,
                        coarse_flux: np.ndarray, outputs: int,
                        fine_vertices: np.ndarray, fine_triangles: np.ndarray) -> np.ndarray:
    """Restrict a coarse RT0 field to one uniform-red refinement.

    ``red_refine`` emits exactly four children per parent, preserving parent
    order.  Integrated fine-edge fluxes are evaluated from the coarse affine
    field; the result is an algebraically conforming fine RT0 initialization.
    """
    coarse_vertices = np.asarray(coarse_vertices, dtype=float)
    coarse_triangles = np.asarray(coarse_triangles, dtype=np.int64)
    fine_vertices = np.asarray(fine_vertices, dtype=float)
    fine_triangles = np.asarray(fine_triangles, dtype=np.int64)
    c_interior, _, c_local = mesh_edge_structure(coarse_triangles)
    f_interior, _, f_local = mesh_edge_structure(fine_triangles)
    coarse_flux = np.asarray(coarse_flux, dtype=float).reshape(len(c_interior), outputs)

    # Local outward integrated fluxes on every coarse triangle.
    c_lf = np.zeros((len(coarse_triangles), 3, outputs), dtype=float)
    for ti in range(len(coarse_triangles)):
        for lv in range(3):
            ei, sign = c_local[ti][lv]
            if ei >= 0:
                c_lf[ti, lv] = sign * coarse_flux[ei]

    areas = triangle_areas(coarse_vertices, coarse_triangles)
    out = np.zeros((len(f_interior), outputs), dtype=float)
    # Recover the first incident fine triangle and its local edge index.
    edge_touches: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ti, tri in enumerate(fine_triangles):
        for lv, (a, b) in enumerate(((tri[1], tri[2]), (tri[2], tri[0]), (tri[0], tri[1]))):
            edge_touches.setdefault(tuple(sorted((int(a), int(b)))), []).append((ti, lv))
    edge_index = {edge: i for i, edge in enumerate(f_interior)}
    for edge, ei in edge_index.items():
        ti, lv = sorted(edge_touches[edge])[0]
        parent = ti // 4
        tri = fine_triangles[ti]
        if lv == 0:
            a, b = int(tri[1]), int(tri[2])
        elif lv == 1:
            a, b = int(tri[2]), int(tri[0])
        else:
            a, b = int(tri[0]), int(tri[1])
        va, vb = fine_vertices[a], fine_vertices[b]
        midpoint = 0.5 * (va + vb)
        normal_length = np.array([vb[1] - va[1], -(vb[0] - va[0])])
        ctri = coarse_triangles[parent]
        psi = np.zeros((outputs, 2), dtype=float)
        for clv in range(3):
            psi += c_lf[parent, clv, :, None] * (
                (midpoint - coarse_vertices[int(ctri[clv])]) / (2.0 * areas[parent])
            )[None, :]
        local_outward = psi @ normal_length
        _, sign = f_local[ti][lv]
        out[ei] = local_outward / sign
    return out
