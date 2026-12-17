"""Per-trajectory event accounting. Failed samples stay in all denominators."""
from __future__ import annotations

import math
from collections import Counter
import torch

from .bank import energy, finite

MODULES = ("ok", "observation", "transition", "assimilation", "prediction",
           "mpc_gradient", "action", "pde_solver", "physical_cost")
CHECKS = (20, 50, 100, 200, 500)


def signed_first(bad):
    """Step of the first true flag, 1 based, -1 denotes right-censoring."""
    return torch.where(bad.any(1), bad.int().argmax(1)+1, -1)


def event_codes(y, aux, plan, a, u1, cost):
    code = torch.zeros(len(a), dtype=torch.long, device=a.device)

    def mark(mask, name):
        code[(code == 0) & mask] = MODULES.index(name)

    if y is not None:
        mark(~finite(y), "observation")
    if aux:
        mark(~finite(aux["prior"]), "transition")
        mark(~finite(aux["posterior"]) | ~aux["covariance_finite"], "assimilation")
    if plan:
        mark(plan["mpc_issue"] == 1, "prediction")
        mark(plan["mpc_issue"] == 2, "mpc_gradient")
        mark(plan["mpc_issue"] == 3, "action")
    mark(~finite(a), "action")
    mark(~finite(u1), "pde_solver")
    mark(~torch.isfinite(cost), "physical_cost")
    return code


def describe(x):
    x = x.detach().double()
    return float(x.mean()) if torch.isfinite(x).all() and x.numel() else None


def list_finite(x):
    return [float(v) if math.isfinite(v) else None for v in x.detach().cpu().tolist()]


def step_metrics(trace, zero, horizon):
    c = trace["cost"][:, :horizon]
    j = trace["cumulative"][:, horizon - 1]
    j0 = torch.zeros_like(j)
    for value in zero[:, :horizon].unbind(1):
        j0 = j0 + value
    valid = torch.isfinite(j0) & (j0 > 0) & torch.isfinite(j)
    g = torch.where(valid, ((j0-j)/j0.clamp_min(1.e-6))*100., torch.nan)
    phys = trace["physical_flag"][:, :horizon].any(1)
    lat = trace.get("latent_flag")
    lat = lat[:, :horizon].any(1) if lat is not None else None
    k = max(1, math.ceil(.1*len(j)))
    invalid = ~torch.isfinite(g)
    ans = dict(n=len(j), mean_gain=describe(g), mean_cost=describe(j), mean_zero_cost=describe(j0),
               conditional_finite_gain=describe(g[~invalid]), n_nonfinite=int(invalid.sum()),
               n_zero_invalid=int((~torch.isfinite(j0) | (j0 <= 0)).sum()),
               negative_or_nonfinite=float(((g < 0) | invalid).float().mean()),
               worst10=describe(g.sort().values[:k]) if not invalid.any() else None,
               physical_failures=int(phys.sum()), latent_failures=int(lat.sum()) if lat is not None else None,
               raw_cost=list_finite(j), zero_cost=list_finite(j0), gain=list_finite(g),
               state_cost=list_finite(trace["field"][:, :horizon].sum(1)),
               action_cost=list_finite(trace["effort"][:, :horizon].sum(1)))
    return ans


def summarize(trace, bank):
    h = bank["horizon"]
    cp = sorted(set(v for v in (*CHECKS, h) if v <= h))
    bad = trace["module"] != 0
    first = signed_first(bad)
    event = trace["module"][torch.arange(len(first)), (first - 1).clamp(min=0)]
    results = dict(pair_id=bank["pair_id"], input_id=bank["input_id"], evaluation_seed=bank["eval_seed"],
                   n=len(first), offset=bank["offset"], horizon=h, period=bank["period"],
                   pde_dt=bank["dt"], pde_substeps=bank["substeps"],
                   first_nonfinite=first.tolist(), first_module=event.tolist(),
                   module_counts=dict(Counter(MODULES[int(i)] for i in event)),
                   first_physical=signed_first(trace["physical_flag"]).tolist(),
                   first_latent=signed_first(trace["latent_flag"]).tolist() if "latent_flag" in trace else None,
                   by_horizon={str(t): step_metrics(trace, bank["zero"], t) for t in cp})
    for key in ("action_norm", "saturation", "action_change", "prior_norm", "posterior_norm",
                "rel_l2", "control_error", "dH_prop", "dH_assim", "innovation", "nis", "gain",
                "gain_difference", "mixing", "predicted", "realized_one", "predicted_one",
                "gradient_first", "gradient_last", "planning_ms", "fallback"):
        if key in trace:
            results[key] = describe(trace[key])
    return results


class Spectrum:
    """Parseval-normalized shell sums including all spatial frequencies."""
    def __init__(self, pde):
        self.pde = pde
        if pde.spatial_dim == 2:
            n = pde.resolution
            k = torch.fft.fftfreq(n, d=1./n)
            self.idx = torch.sqrt(k[:, None]**2 + k[None, :]**2).round().long().flatten()
            self.bins = int(self.idx.max()) + 1

    def measure(self, state):
        env = self.pde
        n = len(state)
        if state.ndim == 3:
            power = torch.fft.rfft(state, norm="forward").abs().square().mean(1)
            power[:, 1:-1] *= 2
            courant = state.abs().flatten(1).amax(-1)*env.dt*env.n_grid/env.length
            return dict(spectrum=power, courant=courant)
        spec = torch.fft.fft2(state, norm="forward")
        weights = .5 * spec.abs().square().mean(1).flatten(1)
        power = weights.new_zeros(n, self.bins).scatter_add_(1, self.idx.expand(n,-1), weights)
        psi = torch.fft.rfft2(state) * env.inv_k2
        u = torch.fft.irfft2(1j * env.ky * psi)
        v = torch.fft.irfft2(-1j * env.kx * psi)
        kinetic = .5 * (u.square()+v.square()).flatten(1).mean(-1)
        courant = (u.abs()+v.abs()).flatten(1).amax(-1)*env.dt*env.resolution/(2*math.pi)
        return dict(spectrum=power, kinetic=kinetic, courant=courant)
