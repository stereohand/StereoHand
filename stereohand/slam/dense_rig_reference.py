"""Dense fixed-rig calibrated pose/pointmap-scale optimization.

Inspired by MASt3R-SLAM calibrated pixel + log-depth residuals, analytic
Jacobians, Huber IRLS and normal-equation accumulation. This is a constrained
rig adaptation, not upstream Sim3 backend: each time has SE3 pose, each eye a
pointmap log-scale. Known stereo baseline fixes metric scale. No per-pixel XYZ
optimization, no SciPy, no 128-point budget, no target FFS-consistency gate.
"""

import time
from dataclasses import dataclass
import torch


def skew(x):
    a, b, c = x.unbind(-1)
    z = torch.zeros_like(a)
    return torch.stack((z, -c, b, c, z, -a, -b, a, z), -1).reshape(*x.shape[:-1], 3, 3)


def exp_se3(v):
    M = torch.zeros(4, 4, device=v.device, dtype=v.dtype)
    M[:3, :3] = skew(v[3:])
    M[:3, 3] = v[:3]
    return torch.matrix_exp(M)


@dataclass
class Factor:
    source: int  # global eye ID: 2*time_index+eye
    target: int
    data: torch.Tensor  # source XYZ, target u,v, target logZ, confidence weight


def linearize(T, scale, K, E, factor, jacobian=True):
    """Left world SE3 increments. columns: pose_i6, pose_j6, scale_s, scale_t."""
    s, t = factor.source, factor.target
    i, j = s // 2, t // 2
    d = factor.data
    q = d[:, :3] * scale[s].exp()
    a = (q - E[s, :3, 3]) @ E[s, :3, :3]
    world = a @ T[i, :3, :3].T + T[i, :3, 3]
    y = (world - T[j, :3, 3]) @ T[j, :3, :3]
    z = y @ E[t, :3, :3].T + E[t, :3, 3]
    zz = z[:, 2].clamp_min(1e-4)
    pred = torch.stack(
        (K[t, 0, 0] * z[:, 0] / zz + K[t, 0, 2], K[t, 1, 1] * z[:, 1] / zz + K[t, 1, 2], zz.log()),
        -1,
    )
    meas = torch.cat((d[:, 3:5], (d[:, 5] + scale[t])[:, None]), -1)
    sigma = d.new_tensor([1.0, 1.0, 10.0])
    r = (pred - meas) / sigma
    # Penalize invalid trial cheirality via cost rejection in solver.
    positive = z[:, 2] > 0.01
    if not jacobian:
        return r, positive
    B = torch.zeros(len(d), 3, 3, device=d.device, dtype=d.dtype)
    B[:, 0, 0] = K[t, 0, 0] / zz
    B[:, 0, 2] = -K[t, 0, 0] * z[:, 0] / zz.square()
    B[:, 1, 1] = K[t, 1, 1] / zz
    B[:, 1, 2] = -K[t, 1, 1] * z[:, 1] / zz.square()
    B[:, 2, 2] = 1 / zz
    B = B / sigma[:, None]
    A = E[t, :3, :3] @ T[j, :3, :3].T
    pose = torch.cat((A.expand(len(d), -1, -1), -A @ skew(world)), dim=-1)
    Jpose = B @ pose
    ds = q @ E[s, :3, :3] @ T[i, :3, :3].T @ T[j, :3, :3] @ E[t, :3, :3].T
    Js = (B @ ds[:, :, None])[:, :, 0]
    Jt = torch.zeros_like(Js)
    Jt[:, 2] = -0.1
    return r, torch.cat((Jpose, -Jpose, Js[:, :, None], Jt[:, :, None]), -1), positive


def robust_cost(r, w, huber=True):
    if not huber:
        return (w[:, None] * 0.5 * r.square()).sum()
    a = r.abs()
    return (w[:, None] * torch.where(a <= 1.345, 0.5 * r.square(), 1.345 * (a - 0.6725))).sum()


@torch.no_grad()
def solve(
    T, scale, K, E, factors, active_frames=None, max_iters=15, stop_relative=True, huber=True
):
    """All retained dense observations contribute; one pose anchor/component."""
    begin = time.monotonic()
    T = T.clone()
    scale = scale.clone()
    active = set(range(len(T))) if active_frames is None else set(active_frames)
    factors = [f for f in factors if f.source // 2 in active or f.target // 2 in active]
    factors = [f for f in factors if len(f.data) > 0]
    if not factors:
        return T, scale, {"accepted": False, "reason": "no_factors"}
    participating = {v // 2 for f in factors for v in (f.source, f.target)}
    parent = {i: i for i in participating}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for f in factors:
        parent[root(f.source // 2)] = root(f.target // 2)
    comps = {}
    for i in participating:
        comps.setdefault(root(i), set()).add(i)
    fixed = participating - active
    for comp in comps.values():
        if not comp & fixed:
            fixed.add(min(comp))
    pids = sorted((participating & active) - fixed)
    sids = sorted({v for f in factors for v in (f.source, f.target) if v // 2 in active})
    pi = {i: 6 * n for n, i in enumerate(pids)}
    si = {v: 6 * len(pids) + n for n, v in enumerate(sids)}
    dim = 6 * len(pids) + len(sids)
    packed = []
    for f in factors:
        original = []
        cols = []
        for side, fr in enumerate((f.source // 2, f.target // 2)):
            if fr in pi:
                original += list(range(side * 6, side * 6 + 6))
                cols += list(range(pi[fr], pi[fr] + 6))
        for src, v in ((12, f.source), (13, f.target)):
            if v in si:
                original.append(src)
                cols.append(si[v])
        # Same-time stereo has cancelling pose columns; merge duplicates.
        unique = sorted(set(cols))
        mapping = torch.zeros(14, len(unique), device=T.device, dtype=T.dtype)
        for a, b in zip(original, cols):
            mapping[a, unique.index(b)] += 1
        packed.append((f, torch.tensor(unique, device=T.device), mapping))

    def cost(t, a):
        c = T.new_zeros((), dtype=torch.float64)
        bad = 0
        for f, _, _ in packed:
            r, ok = linearize(t, a, K, E, f, False)
            c += robust_cost(r, f.data[:, 6], huber).double()
            bad += (~ok).sum()
        return float(c), int(bad)

    current, bad = cost(T, scale)
    initial = current
    history = [{"iteration": 0, "cost": current}]
    lam = 1e-3
    converged = False
    accepted_steps = 0
    for it in range(max_iters):
        H = torch.zeros(dim, dim, device=T.device, dtype=torch.float64)
        g = torch.zeros(dim, device=T.device, dtype=torch.float64)
        for f, cols, mapping in packed:
            r, J, ok = linearize(T, scale, K, E, f)
            # Invalid input factors are already removed at construction.
            robust = (
                torch.minimum(torch.ones_like(r), 1.345 / r.abs().clamp_min(1e-12))
                if huber
                else torch.ones_like(r)
            )
            w = (f.data[:, 6, None] * robust).sqrt()
            J = (J @ mapping * w[:, :, None]).reshape(-1, len(cols)).double()
            rr = (r * w).reshape(-1).double()
            H[cols[:, None], cols[None, :]] += J.T @ J
            g[cols] += J.T @ rr
        accepted = False
        step_norm = 0.0
        for trial in range(6):
            delta = torch.linalg.solve(H + torch.diag(H.diag().clamp_min(1.0) * lam), -g).to(
                T.dtype
            )
            # Limit pathological trial size, keeping one common step scale.
            maxpose = max(
                [float(torch.linalg.vector_norm(delta[j : j + 6])) for j in pi.values()] or [0.0]
            )
            maxscale = max([abs(float(delta[j])) for j in si.values()] or [0.0])
            delta /= max(1.0, maxpose / 0.2, maxscale / 0.2)
            nt = T.clone()
            na = scale.clone()
            for fr, j in pi.items():
                nt[fr] = exp_se3(delta[j : j + 6]) @ T[fr]
            for v, j in si.items():
                na[v] += delta[j]
            value, nbad = cost(nt, na)
            if value < current and nbad <= bad:
                old = current
                T, scale, current, bad = nt, na, value, nbad
                lam = max(lam / 3, 1e-8)
                accepted = True
                accepted_steps += 1
                step_norm = float(torch.linalg.vector_norm(delta))
                break
            lam *= 10
        history.append(
            {
                "iteration": it + 1,
                "cost": current,
                "accepted": accepted,
                "lambda": lam,
                "step_norm": step_norm,
                "gradient_inf": float(g.abs().max()),
            }
        )
        if accepted and (
            (stop_relative and (old - current) / max(old, 1.0) < 1e-5) or step_norm < 1e-5
        ):
            converged = True
            break
        if not accepted:
            break
    return (
        T,
        scale,
        {
            "accepted": accepted_steps > 0,
            "converged": converged,
            "cost_before": initial,
            "cost_after": current,
            "iterations": len(history) - 1,
            "history": history,
            "observations": sum(len(f.data) for f in factors),
            "directed_factors": len(factors),
            "pose_variables": len(pi),
            "depth_scale_variables": len(si),
            "anchors": sorted(fixed),
            "seconds": time.monotonic() - begin,
            "invalid_projections": bad,
        },
    )
