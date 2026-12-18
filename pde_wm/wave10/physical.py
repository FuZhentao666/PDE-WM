"""Batched BW1000 full-state interventions. Privileged arms are never candidates.

Every arm has its own physical state. A single solver call advances all arms
under the same instantaneous forcing. The zero trajectory here is device-local.
"""
from __future__ import annotations

import time

import torch

from .bank import case, effort, energy, f_at, finite, step
from .common import atomic, environment, ident, tensor_id
from .telemetry import event_codes, summarize


def actuator(pde):
    basis = pde.actuator_basis if pde.spatial_dim == 1 else pde.ctrl_curls
    return basis.flatten(1) * (pde.dt * pde.substeps)


def maps(pde):
    """Quadratic approximation x_next ~= x_free + U' a, normalized like the physical loss."""
    mat = actuator(pde)
    dim = mat.shape[-1]
    factor = (1. if pde.spatial_dim == 1 else .5) / dim
    ridge = .01 / len(mat)
    gram = factor * mat.double() @ mat.double().T
    hess = gram + ridge * torch.eye(len(mat), dtype=gram.dtype, device=gram.device)
    return (factor * torch.linalg.solve(hess, mat.double())).T.float().contiguous(), hess.float()


def _device(device):
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Requires one allocated device per worker")
        torch.cuda.set_device(0)
        return torch.cuda.get_device_name()
    return "cpu"


@torch.no_grad()
def run(out, *, env, ds, schedule, n, horizon, device="cuda", protocol=1, phase_oracle=False):
    if protocol != 1:
        raise ValueError(protocol)
    name = _device(device)
    bank = case(env, ds, schedule, "dev", n=n, horizon=horizon)
    pde = environment(bank["meta"])
    proj, h = maps(pde)
    if phase_oracle:
        from .forcing import coefficients, geometry, feedback
        operators, _ = geometry(pde,device)
        labels = ["zero", "work_025","span_025","orthogonal_025","force_025","force_05","force_1"]
    else:
        labels = ["zero", "work_025", "work_05", "work_1", "free_05", "free_1", "gradient"]
    proj, h, pde = proj.to(device), h.to(device), pde.to(device)
    init = bank["initial"].to(device)
    z = init.new_zeros(n, pde.action_dim)
    fp = bank["forcing"]
    if fp is not None:
        fp = fp.to(device)
    u = init.repeat((len(labels),) + (1,)*(init.ndim-1))
    threshold = 100.*energy(u).clamp_min(1.)
    prev = z.repeat(len(labels), 1)
    costs = prev.new_zeros(len(prev))
    track = {}
    t0 = time.monotonic()
    inv = torch.linalg.inv(h.cpu().double()).to(device, torch.float32)
    for k in range(horizon):
        f = f_at(fp, k)
        if f is not None:
            f = f.repeat(len(labels), 1)
        work = (-u[n:4*n].flatten(1) @ proj).clamp(-1.2, 1.2)
        if phase_oracle:
            load = feedback(-coefficients(f[:n]) @ operators["map"],"forcing_span",operators)
            action = torch.cat((z,.25*work[:n],.25*feedback(work[n:2*n],"forcing_span",operators),
                                .25*feedback(work[2*n:],"orthogonal",operators),.25*load,.5*load,load))
        else:
            ff = None if f is None else f[4*n:6*n]
            predicted = step(pde, u[4*n:6*n], z.repeat(2, 1), ff, bank["param"])
            free = (-predicted.flatten(1) @ proj).clamp(-1.2, 1.2)
            # One exact gradient of true next-state energy, preconditioned at zero action.
            with torch.enable_grad():
                act = z.clone().requires_grad_()
                last = step(pde, u[6*n:], act, None if f is None else f[6*n:], bank["param"])
                grad = torch.autograd.grad(energy(last).sum(), act)[0]
            action = torch.cat((z, .25*work[:n], .5*work[n:2*n], work[2*n:],
                                .5*free[:n], free[n:], (-.5*grad @ inv).clamp(-1.2, 1.2)))
        u1 = step(pde, u, action, f, bank["param"])
        field, fee = energy(u1), effort(action)
        cost = field + fee
        costs = costs + cost
        row = dict(cost=cost, field=field, effort=fee, action=action, cumulative=costs,
                   action_norm=action.norm(dim=1), action_change=(action-prev).norm(dim=1),
                   saturation=torch.where(finite(action), (action.abs() >= 1.2-1e-5).float().mean(-1), torch.nan),
                   physical_flag=~finite(u1) | ~costs.isfinite() | (field > threshold),
                   module=event_codes(None, None, None, action, u1, costs))
        for key, val in row.items():
            track.setdefault(key, []).append(val)
        prev, u = action, u1
        if k % 25 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            print(k, horizon, time.monotonic()-t0, flush=True)
    tracks = {key: torch.stack(seq, 1).cpu() for key, seq in track.items()}
    cpu_zero = bank["zero"][:, :horizon]
    zero = tracks["field"][:n]
    bank["zero"] = zero
    bank["pair_id"] = ident(dict(parent=bank["pair_id"], zero=tensor_id(zero), backend=device))
    rows = {}
    for i, label in enumerate(labels):
        t = {key: val[i*n:(i+1)*n] for key, val in tracks.items()}
        rows[label] = summarize(t, bank)
    atomic(out / "privileged.pt", dict(trace=tracks, labels=labels, pair_id=bank["pair_id"]))
    return dict(device_name=name, evaluation_seed=bank["eval_seed"], rows=rows,
                max_one_step_zero_difference=float((zero[:, 0]-cpu_zero[:, 0]).abs().max()),
                zero_id=tensor_id(zero), input_id=bank["input_id"],
                max_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
