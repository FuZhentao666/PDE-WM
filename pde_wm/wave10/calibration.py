"""Conditional Kalman gain interpolation trained only on original training histories."""
from __future__ import annotations

import torch
from .common import base, dataset, hashes, ident, load
from .filters import FrozenFilter, norm, projections, trace


def solve_ridge(x, change, target, penalty=.01):
    """Minimize ||target - change * (features @ w)||², ridge toward the 50/50 mix."""
    x, change, target = x.double(), change.double(), target.double()
    weights = change.square().sum(1)
    scale = weights.sum().clamp_min(1.e-12)
    design = x.T @ (weights[:, None]*x) / scale
    rhs = x.T @ ((target-.5*change)*change).sum(1) / scale
    eye = torch.eye(len(design), device=design.device, dtype=design.dtype)
    return torch.linalg.solve(design + penalty*eye, rhs).float()


class Interpolator:
    """Estimate the preferable update conditional on information available at a sensor update."""
    def __init__(self, task):
        self.task = task
        self.params = None
        self.record = False
        self.row = None

    def __call__(self, prior, p, nu, nis, m, gain, ad, fx, k):
        diff = ad-fx
        one = torch.ones_like(nis)
        features = torch.stack((one, one*int(k == 0), one/(k+1.), m.mean(-1),
                                (nis.clamp_min(0.) / m.sum(-1).clamp_min(1.)).log1p(),
                                norm(prior).log1p(), trace(p).clamp_min(0.).log1p(),
                                norm(gain).log1p(), norm(diff).log1p(), norm(ad).log1p(),
                                norm(diff @ self.task.T).log1p(),
                                ((ad*fx).sum(1)/(norm(ad)*norm(fx)).clamp_min(1.e-8))), dim=1)
        if self.record:
            self.row = (features, diff, prior+fx)
        if self.params is None:
            return .5*one
        pred = .5 + features @ self.params
        # Finite laws remain defined if an upstream numerical failure has already occurred.
        return torch.where(pred.isfinite(), pred.clamp(0., 1.), .5*one)


@torch.no_grad()
def fit(model, env, ds, mode):
    if mode not in ("gate_state", "gate_task"):
        raise ValueError(mode)
    train = load(dataset(env, ds))["train_100"]
    pack = load(base(env, ds)/"anchor.pt")
    if hashes(train) != pack["info"]["train"]:
        raise ValueError("Mismatched gain calibration split")
    f = model.belief_filter
    w = projections(dict(a_lin=f.a_lin, b_lin=f.b_lin))
    weight = w if mode == "gate_task" else f.eye_lat
    rule = Interpolator(w)
    rule.record = True
    y, mask, actions = (train[k] for k in ("y_sparse", "mask", "a"))
    z = model.encode_privileged(train["u"].flatten(0, 1)).view(len(y), y.shape[1], -1)
    for _ in range(2):
        filt = FrozenFilter(model, mode, rule)
        xs, changes, targets = [], [], []
        for k in range(y.shape[1]):
            last = actions[:, k-1] if k else torch.zeros_like(actions[:, 0])
            filt.update(k, y[:, k], mask[:, k], last)
            x, diff, baseline = rule.row
            xs.append(x)
            changes.append(diff @ weight.T)
            targets.append((z[:, k]-baseline) @ weight.T)
        rule.params = solve_ridge(torch.cat(xs), torch.cat(changes), torch.cat(targets))
        if not rule.params.isfinite().all():
            raise FloatingPointError("Nonfinite interpolation fit")
    rule.record, rule.row = False, None
    return rule, dict(coefficients=rule.params.tolist(), calibration_split=ident(pack["info"]["train"]))
