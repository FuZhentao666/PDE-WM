"""Instrumented projected Adam. Extra penalties affect plans, never scores."""
from __future__ import annotations

import math
import time
import torch
from .bank import energy, effort, finite, step, f_at
from .filters import norm

BOUND = 1.2


def linear_rollout(net, z, acts):
    rows = []
    f = net.belief_filter
    for a in acts.unbind(1):
        z = z @ f.a_lin.T + a @ f.b_lin.T + f.f_lin
        rows.append(z)
    return torch.stack(rows, dim=1)


def latent_cost(net, z, actions, linear=False):
    track = linear_rollout(net, z, actions) if linear else net.rollout_latent(z, actions)
    factor = .5 if len(net.spatial_shape) == 2 else 1.
    c = (factor * track.square().sum(-1)).mean(-1) + .01 * actions.square().mean((-1, -2))
    return c, track


def true_rollout(pde, state, actions, fp=None, param=None, fields=False):
    """Only for audit/oracle use. Each step consumes the matching future forcing."""
    costs, states = [], []
    if fp is not None and fp.ndim == 3 and fp.shape[1] < actions.shape[1]:
        raise ValueError("Unavailable future forcing")
    for j, a in enumerate(actions.unbind(1)):
        state = step(pde, state, a, f_at(fp, j), param)
        costs.append(energy(state) + effort(a))
        if fields:
            states.append(state)
    return torch.stack(costs, 1), (torch.stack(states, 1) if fields else state)


def shifted(plan):
    return torch.cat((plan[:, 1:], torch.zeros_like(plan[:, :1])), 1)


def optimize(net, start, previous, warm=None, steps=20, length=6, policy="original", reg=None,
             covariance=None, oracle=None, capture=False, lr=.15):
    """Match GradientHybridLatentMPC(cem_iters=0), including its budget-dependent decay."""
    t0 = time.perf_counter()
    n, adim = previous.shape
    if length < 1 or steps < 1:
        raise ValueError("Positive planning length and step count required")
    if warm is None:
        warm = previous.new_zeros((n, length, adim))
    center = warm[:, :length].detach().clamp(-BOUND, BOUND)
    a = center.clone().requires_grad_(True)
    z = start.detach()
    m, v = torch.zeros_like(a), torch.zeros_like(a)
    g0 = last = None
    step_bad = torch.zeros(n, dtype=torch.long, device=a.device)
    reason = torch.zeros_like(step_bad)
    history = []

    def objective(act):
        if oracle is not None:
            pde, fp, param = oracle
            c, track = true_rollout(pde, z, act, fp, param)
            base = c.mean(1)
            return base, base
        base, track = latent_cost(net, z, act)
        if policy in ("original", "trust", "fallback"):
            return base, base
        if policy == "action":
            extra = (.05 if reg is None else reg) * act.square().mean((-1, -2))
        elif policy == "smooth":
            delta = act - torch.cat((previous[:, None], act[:, :-1]), 1)
            extra = (.1 if reg is None else reg) * delta.square().mean((-1, -2))
        elif policy == "anchor":
            lin = latent_cost(net, z, act, linear=True)[0]
            extra = (.5 if reg is None else reg) * (lin - base)
        elif policy == "uncertainty":
            if covariance is None:
                raise ValueError("Uncertainty penalty needs a shadow covariance")
            # First-order state energy standard deviation using a linearized anchor covariance.
            p = covariance
            f = net.belief_filter
            var = []
            for zh in track.unbind(1):
                p = f.a_lin @ p @ f.a_lin.T + f.q_cov
                var.append((zh * (p @ zh[..., None]).squeeze(-1)).sum(-1))
            sd = torch.stack(var, 1).clamp_min(1e-12).sqrt()
            extra = (.5 if reg is None else reg) * (1. if len(net.spatial_shape) == 2 else 2.) * sd.mean(1)
        else:
            raise ValueError(policy)
        return base + extra, base

    def mark(bad, code, j):
        take = bad & (reason == 0)
        reason[take] = code
        step_bad[take] = j

    with torch.enable_grad():
        for j in range(steps):
            loss, pred = objective(a.clamp(-BOUND, BOUND))
            grad = torch.autograd.grad(loss.sum(), a)[0]
            with torch.no_grad():
                last = norm(grad)
                if j == 0:
                    g0 = last.clone()
                mark(~torch.isfinite(loss), 1, j+1)
                mark(~finite(grad), 2, j+1)
                if capture:
                    history.append(dict(iteration=j, plan=a.detach().clone(), pred=pred.detach(),
                                        objective=loss.detach(), grad=last,
                                        elapsed_ms=1.e3 * (time.perf_counter()-t0)))
                rate = lr
                if steps > 6 and j >= steps // 2:
                    frac = float(j-steps//2) / max(1, steps-steps//2)
                    rate = lr*(1.-.7*frac)
                m.mul_(.9).add_(grad, alpha=1.-.9)
                v.mul_(.999).addcmul_(grad, grad, value=1.-.999)
                size = rate * math.sqrt(1. - .999**(j+1)) / (1. - .9**(j+1))
                a.sub_(size*m / (v.sqrt()+1.e-8))
                a.clamp_(-BOUND, BOUND)
                if policy == "trust":
                    delta = .30 if reg is None else reg
                    a.clamp_(center - delta, center + delta)
                mark(~finite(a), 3, j+1)
    with torch.no_grad():
        loss, pred = objective(a)
        mark(~torch.isfinite(loss), 1, steps+1)
        elapsed = 1.e3*(time.perf_counter()-t0)
        if capture:
            history.append(dict(iteration=steps, plan=a.detach().clone(), pred=pred,
                                objective=loss, grad=None, elapsed_ms=elapsed))
        aux = dict(predicted=pred, internal=loss, gradient_first=g0, gradient_last=last,
                   mpc_issue=reason, mpc_issue_iter=step_bad, planning_ms=pred.new_full((n,), elapsed))
    return a.detach(), aux, history
