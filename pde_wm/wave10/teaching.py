"""Training-only continuations for the decision observers. No test or validation access."""
from __future__ import annotations

import math
import time

import torch

from .bank import energy, f_at, finite, step
from .common import atomic, base, dataset, environment, hashes, ident, load
from .physical import _device, maps


def layout(meta, name="default"):
    """Construct on CPU, including the historical endpoint grid for cross-device parity."""
    n = meta["spatial_shape"][0]
    m = meta["num_sensors"]
    if name not in ("default", "shifted"):
        raise ValueError(name)
    l = m if meta["spatial_dim"] == 1 else math.isqrt(m)
    if meta["spatial_dim"] == 2 and l*l != m:
        raise ValueError("Only square sensor panels are registered")
    axis = torch.linspace(0., n-1., l).long()
    if name == "shifted":
        axis = ((torch.arange(l, dtype=torch.float64)+.5)*n/l).long()
    return axis if meta["spatial_dim"] == 1 else torch.cartesian_prod(axis, axis)


def file_for(env, ds, shard):
    return base(env, ds) / "continuations_v1" / f"batch_{shard:03d}.pt"


def _streams(env, ds, train, pde, seed, n, horizon):
    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train["u"]), generator=g)[:n]
    if len(indices) != n:
        raise ValueError("Too few training episodes")
    u = train["u"][indices, 0]
    schedule = "unforced"
    fp = None
    if env in ("turb", "jets"):
        schedule = "multi_jump"
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+17)
            fp, _ = pde.sample_forcing_schedule(n, horizon, device=torch.device("cpu"), mode=schedule)
    elif env == "legacy":
        fp = train["forcing_params"][indices]
        schedule = "constant"
    # Coverage of weak, strong, open-loop and stabilizing training behavior.
    # Only a simulator teacher receives x. It is never called in deployment.
    mixture = torch.arange(n) % 8
    scale = .2 + .8 * torch.rand(n, 1, generator=g)
    feedback = torch.where((mixture < 5)[:, None], scale, 0.)
    amp = torch.tensor([.02, .08, .15, .3, .45, .0, .1, .32])[mixture]
    rnd = torch.randn(n, horizon, pde.action_dim, generator=g) * amp[:, None, None]
    return indices, u, fp, schedule, feedback, rnd


@torch.no_grad()
def run(out, *, env, ds, shard, n, horizon, device="cuda", protocol=1, collect_grid=False,
        collect_harmonics=False):
    if collect_grid and collect_harmonics:
        raise ValueError("Use a separate sidecar per design")
    additional = collect_grid or collect_harmonics
    if protocol != 1:
        raise ValueError(protocol)
    name = _device(device)
    pack = load(base(env, ds) / "anchor.pt")
    data = load(dataset(env, ds))
    meta, train = data["meta"], data["train_100"]
    if hashes(train) != pack["info"]["train"]:
        raise ValueError("Training split changed")
    pde = environment(meta)
    proj, h = maps(pde)
    seed = 5_000_000 + 100*ds + shard
    idx, u, fp, schedule, feedback, rnd = _streams(env, ds, train, pde, seed, n, horizon)
    default, shifted = [layout(meta, key).to(device) for key in ("default", "shifted")]
    if additional:
        from .design import positions
        if collect_harmonics:
            from .harmonics import NAMES, signature, sidecar
            coord_id = signature(meta)
        else:
            from .design import NAMES, path, sidecar
            coord_id = load(path(env, ds))["meta"]["coord_id"]
        sites = {j: positions(meta, j, env, ds).to(device) for j in NAMES}
        sensor_log = {j: [] for j in sites}
    proj = proj.to(device)
    basis = pack["anchor"]["pod_basis"].to(device)
    linear = torch.cat([basis/len(basis), proj], dim=1)
    pde, u, feedback, rnd = pde.to(device), u.to(device), feedback.to(device), rnd.to(device)
    if fp is not None:
        fp = fp.to(device)
    start = time.monotonic()
    track = {}
    live = torch.ones(n, dtype=torch.bool, device=device)
    initial = energy(u).clamp_min(1.)
    failed, crossed = ~live, ~live
    for k in range(horizon+1):
        feature = u.flatten(1) @ linear
        z, work = feature.split([basis.shape[1], pde.action_dim], dim=1)
        y = pde.observe_sparse(u, meta["num_sensors"], noise_std=0., sensor_coords=default)[0]
        y_alt = pde.observe_sparse(u, meta["num_sensors"], noise_std=0., sensor_coords=shifted)[0]
        if additional:
            for j, loc in sites.items():
                sensor_log[j].append(pde.observe_sparse(u, meta["num_sensors"], noise_std=0., sensor_coords=loc)[0])
        q = energy(u)
        failed = failed | ~finite(u) | ~q.isfinite()
        crossed = crossed | (q > 100.*initial)
        live = ~failed & ~crossed
        row = dict(clean=y, shifted=y_alt, z=z, work=work, energy=q, valid=live)
        if k < horizon:
            a = (-feedback * work.clamp(-1.2, 1.2) + rnd[:, k]).clamp(-1.2, 1.2)
            row["action"] = a
            u = step(pde, u, a, f_at(fp, k))
        for key, val in row.items():
            track.setdefault(key, []).append(val)
        if k % 40 == 0:
            print(env, ds, shard, k, int(live.sum()), time.monotonic()-start, flush=True)
    payload = {k: torch.stack(v, 1).cpu() for k, v in track.items()}
    # Keep the complete streams, including any invalid prefixes or suffixes.
    meta_out = dict(env=env, ds=ds, training_seed=seed, anchor_id=pack["id"], protocol=protocol,
                    n=n, horizon=horizon, schedule=schedule, input_id=ident(hashes(
                        dict(indices=idx, forcing=fp, feedback=feedback, exploration=rnd))),
                    split="train_100", physical=int((crossed | failed).sum()), nonfinite=int(failed.sum()),
                    usable=int(payload["valid"][:, :-1].sum()), stream_id=ident(hashes(payload)))
    dest = file_for(env, ds, shard)
    if additional:
        if load(dest)["meta"] != meta_out:
            raise ValueError("Replaying the teacher with new sensors changed a trajectory")
        measurements = {j:torch.stack(vals, 1).cpu() for j,vals in sensor_log.items()}
        info = dict(env=env, ds=ds, shard=shard, stream=meta_out["stream_id"], protocol=protocol,
                    coord_id=coord_id, hashes=hashes(measurements))
        dest = sidecar(env,ds,shard)
        if dest.exists() and load(dest)["meta"] != info:
            raise ValueError("Different measurements cached")
        atomic(dest,dict(meta=info, clean=measurements))
        return dict(**info,path=str(dest),hardware=name)
    if dest.exists() and load(dest)["meta"] != meta_out:
        raise ValueError("Existing training continuation differs")
    atomic(dest, dict(meta=meta_out, fields=payload, indices=idx, hessian=h))
    return dict(**meta_out, path=str(dest), hardware=name,
                max_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
