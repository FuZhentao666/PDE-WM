"""Causal six-transition estimate of the phase load in actuator coordinates.

The only calibration labels are train-only load projections from observer.labels.
A masked window retains differences between successive *visible* observations,
including across gaps. Inference uses no PDE, schedule or online linear solve.
"""
from __future__ import annotations

import math
import time

import torch
from torch import nn

from .common import atomic, base, environment, hashes, ident, load, tensor_id
from .design import positions
from .forcing import load_map
from .observer import labels, observer_path
from .physical import actuator

FIXED_SEED = 42
TAPS = 6  # six completed transitions, hence seven observations
RIDGE = 1.e-3  # relative to the mean diagonal of the noisy increment moment
RANK = 2
RANK_TOL = 1.e-5
SENSORS = ("default", "task_grid", "cosine_grid", "sine_grid", "sufficient_grid")


def sensor_geometry(pde, coords):
    """Return the nominal observation response and the fixed load subspace."""
    if (pde.spatial_dim != 2 or coords.ndim != 2 or coords.shape[1] != 2
            or coords.dtype != torch.long or coords.shape[0] < 1
            or (coords < 0).any() or (coords >= pde.resolution).any()):
        raise ValueError("Expected valid planar sensor coordinates")
    sites = coords[:, 0]*pde.resolution + coords[:, 1]
    if len(sites.unique()) != len(sites):
        raise ValueError("Repeated sensor location")
    response = actuator(pde)[:, sites].double().contiguous()
    _, values, axes = torch.linalg.svd(load_map(pde).double(), full_matrices=False)
    if int((values > RANK_TOL*values[0]).sum()) != RANK:
        raise ValueError("Phase-load rank differs from the registered geometry")
    axes = axes[:RANK].contiguous()
    # Pin the arbitrary signs of the two orthonormal rows.
    sign = axes.gather(1, axes.abs().argmax(1, keepdim=True)).sign()
    return response, axes*sign, values


def _bridge(mask):
    """Project raw increments onto observable interval sums, sensor by sensor.

    mask has shape [windows, frames, sensors]. An increment belongs to the
    observed segment numbered by the count of visible frames before its end.
    Leading and trailing unbounded segments carry no measurement.
    """
    count = mask.transpose(1, 2).cumsum(dim=-1)
    before = count[..., :-1]
    known = (before > 0) & (before < count[..., -1:])
    same = before.unsqueeze(-1) == before.unsqueeze(-2)
    p = (same & known.unsqueeze(-1)).to(dtype=mask.dtype)
    return p / p.sum(-1, keepdim=True).clamp_min(1.)


def _complete(raw, projection, relax, momentum):
    """Fixed polynomial approximation to minimum-precision-norm completion.

    Flattened increments are sensor-major, oldest to newest within a sensor.
    With complete observations the projection is the identity so no correction
    is applied. With no visible pair the result is identically zero.
    """
    p = projection.reshape(-1, TAPS, TAPS)

    def project(x):
        return torch.bmm(p, x.reshape(-1, TAPS, 1)).reshape_as(x)

    known = project(raw)
    old = fill = torch.zeros_like(known)
    for beta in momentum.unbind():
        proposal = (known+fill) @ relax
        missing = proposal - project(proposal)
        old, fill = fill, missing + beta*(missing-old)
    return known+fill


class LoadFilter(nn.Module):
    """Drop-in observer.Causal module. Memory contains only sensor-side history."""

    def __init__(self, sensors, actions):
        super().__init__()
        if min(sensors, actions) < 1:
            raise ValueError("Empty observation or action")
        self.sensors, self.actions = sensors, actions
        n = sensors*TAPS
        self.register_buffer("response", torch.zeros(actions, sensors))
        self.register_buffer("directions", torch.zeros(RANK, actions))
        self.register_buffer("weight", torch.zeros(n, RANK))
        self.register_buffer("relax", torch.zeros(n, n))
        self.register_buffer("momentum", torch.zeros(TAPS))

    def forward(self, y, prev_y, mask, prev_mask, previous, memory=None):
        # prev_y and prev_mask are already represented in the ring buffer.
        if (y.ndim != 3 or y.shape[-1] != self.sensors or y.shape != mask.shape
                or previous.shape != (*y.shape[:2], self.actions) or y.shape[1] < 1):
            raise ValueError("Incompatible observation, mask or executed controls")
        n, t, m = y.shape
        if memory is None:
            past = y.new_zeros(n, TAPS, 3*m)
            previous = torch.cat((torch.zeros_like(previous[:, :1]), previous[:, 1:]), dim=1)
        else:
            if memory.shape != (1, n, 3*m*TAPS):
                raise ValueError("Invalid load-filter memory")
            past = memory.reshape(n, TAPS, 3*m)
        visible = mask > 0
        clean = torch.where(visible, y, 0.)
        frames = torch.cat((clean, visible.to(y.dtype), previous @ self.response), dim=-1)
        history = torch.cat((past, frames), dim=1)
        state = history[:, t:].reshape(1, n, 3*m*TAPS).clone()
        windows = history.unfold(1, TAPS+1, 1).transpose(-1, -2).reshape(n*t, TAPS+1, 3*m)
        obs, present, effect = windows.split(m, dim=-1)
        delta = obs[:, 1:] - obs[:, :-1] - effect[:, 1:]
        raw = delta.transpose(1, 2).reshape(n*t, m*TAPS)
        x = _complete(raw, _bridge(present), self.relax, self.momentum)
        p = ((x @ self.weight) @ self.directions).reshape(n, t, self.actions)
        return p, p, state


def _moments(data, response, directions, block):
    """Uncentered fit with zero intercept, never joining separate episodes."""
    clean, work, action, valid = (data[k] for k in ("clean", "work", "action", "valid"))
    if any(x.device.type != "cpu" for x in (clean, work, action, valid, response, directions)):
        raise ValueError("Load filter calibration expects CPU tensors")
    n, t, m = clean.shape
    a = response.shape[0]
    if (block < 1 or response.shape != (a, m) or directions.shape != (RANK, a)
            or work.shape != (n,t,a) or action.shape != (n,t-1,a) or t <= TAPS
            or valid.shape != (n,t) or valid.dtype != torch.bool):
        raise ValueError("Inconsistent training geometry or validity mask")
    if (~valid[:, :-1] & valid[:, 1:]).any() or valid[:, -1].any():
        raise ValueError("Force validity must be a prefix excluding the terminal frame")
    select = valid[:, TAPS:]
    count = int(select.sum())
    if not count:
        raise ValueError("No complete training windows")
    size = m*TAPS
    xx = torch.zeros(size, size, dtype=torch.float64)
    xy = torch.zeros(size, RANK, dtype=torch.float64)
    yy = torch.zeros(a, a, dtype=torch.float64)
    for start in range(0,n,block):
        group = slice(start, start+block)
        y = clean[group].double()
        # delta[:,k] corresponds to the transition k -> k+1. The last
        # increment paired with target work[:,t] uses action[:,t-1].
        delta = y[:, 1:] - y[:, :-1] - action[group].double() @ response
        x = delta.unfold(1, TAPS, 1)[select[group]].reshape(-1, size)
        p = work[group, TAPS:][select[group]].double()
        if not torch.isfinite(x).all() or not torch.isfinite(p).all():
            raise FloatingPointError("Nonfinite valid observation or load")
        xx.addmm_(x.T, x)
        xy.addmm_(x.T, p @ directions.T)
        yy.addmm_(p.T, p)
    return xx/count, xy/count, yy/count, count


def _noise(sensors, sigma):
    """Adjacent increments contain the same sensor error with opposite signs."""
    diff = torch.diff(torch.eye(TAPS+1, dtype=torch.float64), dim=0)
    return sigma**2 * torch.kron(torch.eye(sensors, dtype=torch.float64), diff @ diff.T)


def _iteration(system, chol):
    """Stable Chebyshev recurrence on the unobserved part of the precision."""
    omega = torch.cholesky_inverse(chol)
    spectrum = torch.linalg.eigvalsh(system)
    lo, hi = 1./float(spectrum[-1]), 1./float(spectrum[0])
    rho = (hi-lo)/(hi+lo)
    relax = torch.eye(len(system), dtype=system.dtype) - (2./(hi+lo))*omega
    beta = [0.]
    if TAPS > 1:
        beta.append(rho*rho/(2.-rho*rho))
    for _ in range(2, TAPS):
        num = rho*rho*(1.+beta[-1])
        beta.append(num/(4.-num))
    bound = 0. if rho == 0. else 1./math.cosh(TAPS*math.acosh(1./rho))
    return relax, torch.tensor(beta, dtype=system.dtype), hi/lo, bound


@torch.no_grad()
def fit(data, response, directions, noise, *, block=32):
    """Fit a regularized linear prediction of the *current* projected load."""
    if not math.isfinite(noise) or noise < 0:
        raise ValueError("Invalid observation noise")
    response, directions = response.double(), directions.double()
    xx, xy, yy, count = _moments(data, response, directions, block)
    actions, sensors = response.shape
    if not torch.allclose(directions @ directions.T, torch.eye(RANK, dtype=torch.float64),
                          rtol=1.e-6, atol=1.e-6):
        raise ValueError("Load directions must be orthonormal")
    observed = xx + _noise(sensors, noise)
    ridge = RIDGE*max(1.e-12, float(observed.diagonal().mean()))
    system = observed.clone()
    system.diagonal().add_(ridge)
    chol = torch.linalg.cholesky(system)
    weight = torch.cholesky_solve(xy, chol)
    relax, momentum, condition, bound = _iteration(system, chol)
    net = LoadFilter(sensors, actions)
    for key, value in dict(weight=weight, response=response, directions=directions,
                           relax=relax, momentum=momentum).items():
        getattr(net, key).copy_(value)
    if not all(torch.isfinite(v).all() for v in net.buffers()):
        raise FloatingPointError("Nonfinite calibration result")
    # Full-window training MSE integrates independent additive sensor noise.
    # Include the negligible target component outside the retained subspace.
    mse = (yy.trace() - 2*(xy*weight).sum() + (weight*(observed @ weight)).sum())/actions
    info = dict(rows=count, features=len(system), coefficients=weight.numel(), ridge_actual=ridge,
                expected_train_mse=float(mse), zero_train_mse=float(yy.trace()/actions),
                target_outside_mse=float((yy.trace()-(directions @ yy @ directions.T).trace())/actions),
                normal_equation_residual=float((system @ weight-xy).abs().max()),
                condition=condition, completion_error_factor=bound,
                lag_norm_oldest_first=weight.view(sensors,TAPS,RANK).square().sum((0,2)).sqrt().tolist())
    return net.eval().requires_grad_(False), info


def _protocol(env, ds, coverage, sensors):
    if env not in ("turb","jets") or coverage != "forcing" or sensors not in SENSORS:
        raise ValueError("Load filtering requires a switched planar task and a registered grid")
    return dict(env=env, ds=ds, seed=FIXED_SEED, objective="load_filter", coverage=coverage,
                sensors=sensors, device="cpu", protocol=1, version="increment_load_v1",
                taps=TAPS, rank=RANK, relative_rank_cutoff=RANK_TOL, ridge=RIDGE,
                completion_iterations=TAPS, deterministic=True)


def _read(path, spec):
    obj = load(path)
    info = obj["summary"]
    if any(info.get(k) != v for k,v in spec.items()):
        raise ValueError("Load filter checkpoint protocol mismatch")
    net = LoadFilter(*obj["sizes"])
    net.load_state_dict(obj["model"], strict=True)
    if ident(hashes(net.state_dict())) != info["state_id"]:
        raise ValueError("Load filter checkpoint content mismatch")
    return net.eval().requires_grad_(False), info


def train(out, *, env, ds, seed=FIXED_SEED, objective="load_filter", coverage="forcing",
          sensors="default", device="cpu", protocol=1):
    """One deterministic fit using the same training labels as direct/forcing."""
    if (objective, seed, device, protocol) != ("load_filter", FIXED_SEED, "cpu", 1):
        raise ValueError("Fit load_filter once with seed=42, device=cpu and protocol=1")
    spec = _protocol(env, ds, coverage, sensors)
    torch.set_num_threads(1)
    start = time.monotonic()
    data, _, _, gid, aid, noise = labels(env, ds, coverage, sensors)
    anchor = load(base(env, ds)/"anchor.pt")
    if aid != anchor["id"] or aid != ident(hashes(anchor["anchor"])):
        raise ValueError("Training anchor identity changed")
    meta = anchor["info"]["meta"]
    coords = positions(meta, sensors, env, ds)
    response, directions, singular = sensor_geometry(environment(meta), coords)
    spec.update(anchor_id=aid, stream_id=gid, noise_std=float(noise),
                sensor_id=tensor_id(coords), response_id=tensor_id(response),
                training_labels_id=tensor_id(data["work"]), load_singular_values=singular.tolist())
    dest = observer_path(env, ds, seed, objective, coverage, sensors)
    if dest.exists():
        return _read(dest, spec)[1]
    net, report = fit(data, response, directions, noise)
    n, frames = data["valid"].shape
    model = net.state_dict()
    info = dict(**spec, **report, state_id=ident(hashes(model)), n=n, horizon=frames-1, hardware="cpu",
                invalid_rows=int((~data["valid"][:, :-1]).sum()),
                warmup_rows=int(data["valid"][:, :TAPS].sum()), fit_seconds=time.monotonic()-start,
                path=str(dest), final={"expected_train_mse": report["expected_train_mse"]})
    atomic(dest, dict(model=model, summary=info, sizes=(net.sensors, net.actions)))
    return info


def restore_observer(env, ds, seed, objective, coverage, sensors="default", device="cpu"):
    """Other panel training labels all refer to the same frozen seed-42 model."""
    if objective != "load_filter":
        raise ValueError("Unknown load filter objective")
    spec = _protocol(env, ds, coverage, sensors)
    path = observer_path(env, ds, FIXED_SEED, objective, coverage, sensors)
    net, info = _read(path, spec)
    return net.to(device), info
