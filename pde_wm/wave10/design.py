"""Train-only greedy point selection with an unchanged sensor count and noise.

This is a diagnostic of the observation bottleneck. The covariance update
is linear minimum mean-square estimation. It is not a new design criterion.
"""
from __future__ import annotations

import torch

from .common import atomic, base, dataset, environment, hashes, ident, load, tensor_id
from .physical import maps

from . import harmonics

NAMES = ("random_grid", "state_grid", "task_grid")
DESIGNS = (*NAMES,*harmonics.NAMES)


def order(covariance, cross, count, noise):
    """Greedy decrease in trace of the residual target covariance.

    Maintain the low-rank downdates of Cov(X) and update Cov(X,target)
    directly, so no dense inverse of a field covariance is required.
    """
    m = covariance.shape[0]
    if covariance.shape != (m,m) or cross.shape[0] != m or count > m or count < 1 or noise <= 0.:
        raise ValueError("Invalid measurement design")
    x = cross.clone()
    low = x.new_empty(m, 0)
    sites, drops = [], []
    for _ in range(count):
        var = covariance.diag() - low.square().sum(1) + noise**2
        if var.min() <= 0 or not torch.isfinite(var).all():
            raise FloatingPointError("Design covariance downdate failed")
        score = x.square().sum(1)/var
        score[sites] = -1.
        j = int(torch.argmax(score))
        gain = (covariance[:, j] - low @ low[j])/var[j].sqrt()
        x = x - gain[:,None]*(x[j]/var[j].sqrt())[None,:]
        low = torch.cat((low, gain[:,None]), 1)
        sites.append(j)
        drops.append(float(score[j]))
    return torch.tensor(sites), drops


def path(env, ds):
    return base(env, ds)/"grid_v1.pt"


def sidecar(env, ds, shard):
    return base(env, ds)/"grid_v1"/f"measurements_{shard:03d}.pt"


def positions(meta, name, env, train_ds):
    if name in harmonics.NAMES:
        return harmonics.coordinates(meta,name)
    if name not in NAMES:
        from .teaching import layout
        return layout(meta, name)
    p = load(path(env, train_ds))
    spec, table = p["meta"], p["coordinates"]
    if (spec["env"] != env or spec["ds"] != train_ds or spec["coord_id"] != ident(hashes(table))
            or len(table[name]) != meta["num_sensors"] or spec["source_env"] != meta["env"]):
        raise ValueError("Sensor design protocol mismatch")
    return table[name]


@torch.no_grad()
def fit(out, *, env, ds, protocol=1, device="cpu"):
    if device != "cpu" or protocol != 1:
        raise ValueError("Unregistered layout fit")
    p = load(base(env, ds)/"anchor.pt")
    data = load(dataset(env, ds))
    meta, train = data["meta"], data["train_100"]
    if hashes(train) != p["info"]["train"] or ident(hashes(p["anchor"])) != p["id"]:
        raise ValueError("Training data or POD changed")
    x = train["u"].flatten(0, 1).flatten(1).double()
    x -= x.mean(0,keepdim=True)
    cov = x.T @ x / (len(x)-1)
    u, h = maps(environment(meta))
    # For row p, the squared loss is p H p^T = ||p L||^2 where H = L L^T.
    task = u.double() @ torch.linalg.cholesky(h.double())
    state = p["anchor"]["pod_basis"].double()/x.shape[1]
    count = meta["num_sensors"]
    gen = torch.Generator(device="cpu").manual_seed(62019)
    indices = {"random_grid":torch.randperm(x.shape[1], generator=gen)[:count]}
    progress = {}
    traces = {}
    for name, target in (("state_grid",state), ("task_grid",task)):
        indices[name], progress[name] = order(cov, cov @ target, count, meta["noise_std"])
        traces[name] = float((target.T @ cov @ target).trace())
    coords = {}
    for name, idx in indices.items():
        side = meta["spatial_shape"][0]
        coords[name] = idx if meta["spatial_dim"]==1 else torch.stack((idx//side, idx%side),1)
    info = dict(env=env, ds=ds, protocol=protocol, source_env=meta["env"], rows=len(x), m=count,
                noise=meta["noise_std"], anchor_id=p["id"], split_id=ident(p["info"]["train"]),
                coord_id=ident(hashes(coords)), traces=traces, decreases=progress, seed_random=62019,
                points={k:v.tolist() for k,v in coords.items()})
    if path(env,ds).exists() and load(path(env,ds))["meta"] != info:
        raise ValueError("Different existing design")
    atomic(path(env,ds),dict(meta=info, coordinates=coords))
    return info


def attached(env, ds, shard, name, stream):
    if name in harmonics.NAMES:
        return harmonics.attached(env,ds,shard,name,stream)
    ext = load(sidecar(env,ds,shard))
    loc = load(path(env,ds))
    m = ext["meta"]
    if (m["stream"] != stream or m["coord_id"] != loc["meta"]["coord_id"]
            or tensor_id(ext["clean"][name]) != m["hashes"][name]):
        raise ValueError("Measurements must match both the design and original teacher trajectories")
    return ext["clean"][name]
