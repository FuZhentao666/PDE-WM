"""Decompose physical, same-state one-step action savings exactly.

The zero-action transition is a post hoc counterfactual. The deployed policy
has already produced its actions and never observes this reference.
"""
from __future__ import annotations

import torch

from .bank import step
from .physical import actuator


class WorkAudit:
    def __init__(self, pde, scales, device):
        u = actuator(pde).double()
        self.alpha = (1. if pde.spatial_dim == 1 else .5)/u.shape[1]
        self.U = u.to(device)
        self.H = (self.alpha * u @ u.T + .01/len(u) * torch.eye(len(u), dtype=u.dtype)).to(device)
        self.Q = torch.linalg.solve(self.H.cpu(), self.alpha*u).T.contiguous().to(device)
        self.scale = torch.as_tensor(scales, dtype=torch.double, device=device).view(-1, 1)

    def evaluate(self, x, estimate, action, free, actual):
        x, p = x.double().flatten(1), estimate.double()
        v, w = free.double().flatten(1), actual.double().flatten(1)
        a = action.double()
        # Use a/s to absorb float32 execution rounding. Test scales must be positive.
        s = self.scale
        c = -a/s
        h = c @ self.H
        q, q0 = x @ self.Q, v @ self.Q
        r = w-(v+a @ self.U)
        delta = self.alpha*(v.square()-w.square()).sum(-1)-.01*a.square().mean(-1)
        d = (s*(2.-s)*h*c).sum(-1)
        l = (2.*s*h*(p-c)).sum(-1)
        e = (2.*s*h*(q-p)).sum(-1)
        t = (2.*s*h*(q0-q)).sum(-1)
        effect = -self.alpha*((2*(v+a @ self.U)+r)*r).sum(-1)
        weighted_error = (((p-q) @ self.H)*(p-q)).sum(-1)
        residual = (delta - (d+l+e+t+effect)).abs()
        return dict(saving=delta, magnitude=d, clipping=l, estimation=e, drift=t,
                    response=effect, weighted_error=weighted_error, absolute_residual=residual,
                    saturation_before_scale=(p.abs() >= 1.2).double().mean(1),
                    saturation_after_scale=(a.abs() >= 1.2-1.e-5).double().mean(1))

    def record(self, pde, x, predicted, actions, outcome, forcing, param):
        zero = step(pde, x, torch.zeros_like(actions), forcing, param)
        return self.evaluate(x, predicted, actions, zero, outcome)
