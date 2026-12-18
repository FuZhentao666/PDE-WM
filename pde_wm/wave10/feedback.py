"""Controlled training-only intervention on covariate shift.

A differentiable PDE is an additional resource. Neither the full state nor
its gradient nor future forcing enters the deployed observer. This baseline
must be evaluated separately from purely offline training.
"""
from __future__ import annotations

import math
import time

import torch

from .bank import energy, effort, f_at, step
from .common import atomic, base, dataset, environment, hashes, ident, load
from .observer import Observer, losses, observer_path, restore_observer
from .physical import _device, maps
from .teaching import layout


OPTIONS = {"policy8", "policy1", "joint8", "scratch8", "onpolicy"}


def example_stream(env, pde, train, seed, n, h, noise, m):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(train["u"]), generator=g)[:n]
    init = train["u"][idx, 0]
    if len(init) != n:
        raise ValueError("Insufficient training initial states")
    obs_noise = torch.randn(n, h, m, generator=g)*noise
    fp = None
    if env in ("jets", "turb"):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+17)
            fp, _ = pde.sample_forcing_schedule(n, h, device=torch.device("cpu"), mode="multi_jump")
    elif env == "legacy":
        fp = train["forcing_params"][idx]
    return init, fp, obs_noise


def run(out, *, env, ds, seed, objective, coverage, chunks=256, n=32, span=8,
        scale=.5, device="cuda", protocol=1):
    if protocol != 1 or coverage not in OPTIONS or span != 8 or chunks % 8:
        raise ValueError("Unknown policy intervention")
    name = _device(device)
    data = load(dataset(env, ds))
    meta = data["meta"]
    pack = load(base(env, ds) / "anchor.pt")
    train = data["train_100"]
    if hashes(train) != pack["info"]["train"]:
        raise ValueError("Use training trajectories only")
    pde_cpu = environment(meta)
    proj = maps(pde_cpu)[0].to(device)
    pde = environment(meta).to(device)
    coords = layout(meta).to(device)
    basis = pack["anchor"]["pod_basis"].to(device)
    n_sens = meta["num_sensors"]
    torch.manual_seed(seed)
    net, initial = restore_observer(env, ds, seed, objective, "extended")
    sizes = (n_sens, net.head.out_features, pde.action_dim)
    if coverage == "scratch8":
        # Same train-only normalization, zero action and no inherited neural weights.
        torch.manual_seed(seed)
        fresh = Observer(*sizes)
        for key in ("level", "increment", "direction", "action_rms", "target", "hess"):
            getattr(fresh, key).copy_(getattr(net, key))
        with torch.no_grad():
            fresh.head.weight.zero_()
            fresh.head.bias.zero_()
            fresh.skip.weight.zero_()
        net = fresh
    net.train().to(device).requires_grad_(True)
    spec = dict(env=env, ds=ds, seed=seed, objective=objective, coverage=coverage,
                sensors="default", chunks=chunks, span=span, scale=scale, protocol=protocol,
                n=n, device=device, anchor_id=pack["id"], stream_id=ident(pack["info"]["train"]),
                warm_id=None if coverage == "scratch8" else initial["state_id"])
    dest = observer_path(env, ds, seed, objective, coverage)
    if dest.exists():
        old = load(dest)["summary"]
        if all(old.get(k) == v for k, v in spec.items()):
            return old
        raise ValueError("Different training intervention")
    resume = dest.with_suffix(".resume.pt")
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    start, history = 0, []
    if resume.exists():
        state = load(resume)
        if state["spec"] != spec:
            raise ValueError("Different observer resume keys")
        start = state["index"]
        history = state["history"]
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    qref = energy(train["u"][:, 0]).mean().clamp(min=1e-4).to(device)
    t0 = time.monotonic()
    episode_len = 8*span
    peak = 0
    for index in range(start, chunks):
        if index % 8 == 0:
            stream_seed = 100_000_000 + ds*40_000 + seed*100 + index//8
            field, fp, noise = example_stream(env, pde_cpu, train, stream_seed, n, episode_len,
                                               meta["noise_std"], n_sens)
            field = field.to(device)
            if fp is not None:
                fp = fp.to(device)
            noise = noise.to(device)
            prev_y = noise.new_zeros(n, n_sens)
            prev_m = prev_y
            mask = torch.ones_like(prev_y)
            prev = noise.new_zeros(n, pde.action_dim)
            memory = None
        opt.zero_grad(set_to_none=True)
        scalars, aux = [], []
        for j in range(span):
            k = (index%8)*span+j
            if j == 0 or coverage in ("policy1", "onpolicy"):
                field, prev_y, prev = field.detach(), prev_y.detach(), prev.detach()
                if memory is not None:
                    memory = memory.detach()
            y = pde.observe_sparse(field, n_sens, noise_std=0., noise_override=noise[:, k],
                                   sensor_coords=coords)[0]
            pred, direction, memory = net(y[:, None], prev_y[:, None], mask[:, None],
                                          prev_m[:, None], prev[:, None], memory)
            action = -scale*direction[:, 0].clamp(-1.2, 1.2)
            if coverage in ("joint8", "onpolicy"):
                truth = field.detach().flatten(1)
                target = truth @ proj
                z = truth @ basis / len(basis)
                supervised = losses(net, pred[:, 0], direction[:, 0], z, target, mask[:, 0], objective)
                aux.append(supervised[0])
            # In the one-step baseline the physical derivative stops at each state transition.
            with torch.set_grad_enabled(coverage != "onpolicy"):
                field = step(pde, field, action, f_at(fp, k))
                cost = energy(field) + effort(action)
            scalars.append(cost.mean()/qref)
            prev_y, prev_m, prev = y, mask, action
        physical = torch.stack(scalars).mean()
        if coverage == "onpolicy":
            loss = torch.stack(aux).mean()
        elif coverage == "joint8":
            loss = physical + .1*torch.stack(aux).mean()
        else:
            loss = physical
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
        opt.param_groups[0]["lr"] = .001*(.1+.45*(1.+math.cos(math.pi*index/chunks)))
        if not torch.isfinite(loss*0. + grad + physical):
            # Never let failed training states silently disappear from this objective.
            atomic(out/"training_failure.pt", dict(spec=spec, chunk=index, model=net.state_dict(),
                                                    loss=loss.detach(), grad=grad, state=field.detach()))
            raise FloatingPointError(f"Nonfinite policy objective or derivative at {index}")
        opt.step()
        if device == "cuda":
            peak = torch.cuda.max_memory_allocated()
        if index%8 == 7 or index == 0:
            row = dict(step=index+1, loss=float(loss.detach()), physical=float(physical.detach()),
                       grad=float(grad), max_bytes=peak)
            print(env, coverage, objective, row, round(time.monotonic()-t0, 2), flush=True)
            history.append(row)
        if (index+1)%32 == 0 and index+1 != chunks:
            atomic(resume, dict(spec=spec, index=index+1, optimizer=opt.state_dict(),
                                history=history, model=net.state_dict()))
    model = net.cpu().state_dict()
    info = dict(**spec, hardware=name, max_bytes=peak, state_id=ident(hashes(model)),
                path=str(dest), final=history[-1], episode_len=episode_len)
    atomic(dest, dict(model=model, summary=info, sizes=sizes, progress=history))
    return info
