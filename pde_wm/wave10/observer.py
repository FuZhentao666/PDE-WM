"""Causal state and decision observers with matched training streams.

A model can train on the original short offline episodes alone, or on a
separately identified set of simulator continuations. Labels use only current
training states. Deployment needs observations, masks and previous actions.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import atomic, base, dataset, environment, hashes, ident, load
from .physical import _device, maps
from .teaching import file_for, layout


OBJECTIVES = ("state", "contrast", "direct", "rank")


def observer_path(env, ds, seed, objective, coverage, sensors="default"):
    return base(env, ds) / "observer_v1" / f"{objective}_{coverage}_{sensors}_{seed}.pt"


class Observer(nn.Module):
    def __init__(self, sensors, d, m, hidden=128):
        super().__init__()
        self.core = nn.GRU(3*sensors+m, hidden, batch_first=True)
        self.head = nn.Linear(hidden, d)
        self.skip = nn.Linear(2*sensors+m, d, bias=False)
        self.register_buffer("level", torch.ones(1))
        self.register_buffer("increment", torch.ones(1))
        self.register_buffer("target", torch.ones(1))
        self.register_buffer("direction", torch.zeros(d, m))
        self.register_buffer("hess", torch.eye(m))
        self.register_buffer("action_rms", torch.ones(1))

    def forward(self, y, prev_y, mask, prev_mask, previous, memory=None):
        obs = (y * mask / self.level).clamp(-8., 8.)
        dy = ((y-prev_y) * mask * prev_mask / self.increment).clamp(-8., 8.)
        x = torch.cat((obs, dy, 3.*previous), dim=-1)
        hidden, mem = self.core(torch.cat((x, mask), dim=-1), memory)
        estimate = (self.head(hidden) + self.skip(x))*self.target
        return estimate, estimate @ self.direction, mem


class Causal:
    def __init__(self, observer, reset=False, no_action=False):
        self.observer = observer
        self.no_action = no_action
        self.y = self.mask = self.memory = None
        self.reset = reset

    @torch.no_grad()
    def update(self, k, y, mask, previous):
        if k == 0 or self.reset:
            self.y = self.mask = torch.zeros_like(y)
            self.memory = None
            previous = torch.zeros_like(previous)
        if self.no_action:
            previous = torch.zeros_like(previous)
        estimate, direction, self.memory = self.observer(
            y[:, None], self.y[:, None], mask[:, None], self.mask[:, None], previous[:, None], self.memory)
        self.y, self.mask = y, mask
        return estimate[:, 0], direction[:, 0]


def labels(env, ds, coverage, sensors="default"):
    if env.startswith("cg_"):
        from .external_candidate import labels as cg_labels
        return cg_labels(env, ds, coverage, sensors)
    pack = load(base(env, ds) / "anchor.pt")
    basis = pack["anchor"]["pod_basis"]
    meta = pack["info"]["meta"]
    pde = environment(meta)
    proj, hess = maps(pde)
    w = basis.T @ proj
    from .design import DESIGNS as NAMES, attached, positions
    field = "clean" if sensors in NAMES else dict(default="clean", shifted="shifted")[sensors]
    if coverage == "offline":
        train = load(dataset(env, ds))["train_100"]
        if hashes(train) != pack["info"]["train"]:
            raise ValueError("Training split mismatch")
        u = train["u"]
        clean = pde.observe_sparse(u.flatten(0, 1), meta["num_sensors"], noise_std=0.,
                                   sensor_coords=positions(meta, sensors, env, ds))[0].view(*u.shape[:2], -1)
        z = (u.flatten(2) @ basis) / len(basis)
        work = u.flatten(2) @ proj
        payload = dict(clean=clean, z=z, work=work, action=train["a"], valid=torch.ones_like(z[:, :, 0]).bool())
        gid = ident(pack["info"]["train"])
    elif coverage in ("extended", "noact", "forcing"):
        chunks, ids = [], []
        for i in range(8):
            sample = load(file_for(env, ds, i))
            info, content = sample["meta"], sample["fields"]
            if (info["anchor_id"] != pack["id"] or info["split"] != "train_100"
                    or info["stream_id"] != ident(hashes(content))):
                raise ValueError("Continuation identities differ")
            ids.append(info["stream_id"])
            if sensors in NAMES:
                content["clean"] = attached(env, ds, i, sensors, info["stream_id"])
            chunks.append(content)
        payload = {k: torch.cat([c[v] for c in chunks]) for k, v in
                   zip(("clean", "z", "work", "action", "valid"), (field, "z", "work", "action", "valid"))}
        if coverage=="forcing":
            from .forcing import targets
            targets(env, ds, ids, payload)
        gid = ident(ids)
    else:
        raise ValueError(coverage)
    return payload, w, hess, gid, pack["id"], meta["noise_std"]


def losses(net, pred, act, z, target, valid, objective):
    """Cost contrast at opposite actions is linear in the task coordinates.

    The quadratic error is the unconstrained surrogate regret. The ranking
    term compares the signs of contrasts on each coordinate axis.
    """
    if objective in ("state", "contrast"):
        state_error = ((pred-z)/net.target).square().mean(-1)
    elif objective in ("direct", "rank"):
        state_error = torch.zeros_like(valid)
    else:
        raise ValueError(objective)
    residual = (act-target) / net.action_rms
    regret = ((residual @ net.hess)*residual).mean(-1)
    if objective == "state":
        loss = state_error
    elif objective == "contrast":
        loss = regret + .1*state_error
    elif objective == "direct":
        loss = regret
    else:
        logits = (act @ net.hess)/net.action_rms
        label = (target @ net.hess)/net.action_rms
        ranking = F.softplus(-logits * label.sign()*4.)
        loss = regret + .5*(ranking*label.abs().clamp_max(3.)).mean(-1)
    denom = valid.sum().clamp_min(1.)
    return tuple((x*valid).sum()/denom for x in (loss, state_error, regret))


def train(out, *, env, ds, seed, objective, coverage, sensors="default", device="cuda",
          protocol=1, updates=800):
    if objective not in OBJECTIVES or protocol != 1:
        raise ValueError(objective)
    name = _device(device)
    dest = observer_path(env, ds, seed, objective, coverage, sensors)
    data, w, hess, gid, aid, noise = labels(env, ds, coverage, sensors)
    spec = dict(env=env, ds=ds, seed=seed, objective=objective, coverage=coverage, sensors=sensors,
                updates=updates, protocol=protocol, device=device, stream_id=gid, anchor_id=aid)
    if dest.exists():
        old = load(dest)["summary"]
        if all(old.get(k) == v for k, v in spec.items()):
            return old
        raise ValueError("Existing observer differs")
    valid = data["valid"]
    for field in ("clean", "z", "work", "action"):
        x = data[field]
        data[field] = torch.where(valid[:, :x.shape[1], None], x, 0.)
        if not data[field].isfinite().all():
            raise FloatingPointError("Unaccounted invalid training sample")
    d, m = w.shape
    read = m if objective in ("direct", "rank") else d
    inp = data["clean"].shape[-1]
    torch.manual_seed(seed)
    net = Observer(inp, read, m)
    with torch.no_grad():
        obs = data["clean"]
        net.level.fill_(obs[valid].square().mean().sqrt().clamp_min(.01))
        net.increment.fill_((obs[:, 1:]-obs[:, :-1])[valid[:, 1:]].square().mean().sqrt().clamp_min(.01))
        net.action_rms.fill_(data["work"][valid].square().mean().sqrt().clamp_min(1e-4))
        if objective in ("state", "contrast"):
            net.target.fill_(data["z"][valid].square().mean().sqrt().clamp_min(1e-4))
            net.direction.copy_(w)
        else:
            net.target.copy_(net.action_rms)
            net.direction.copy_(torch.eye(m))
        net.hess.copy_(hess/hess.diagonal().mean())
    net.to(device)
    n, h = data["valid"].shape
    length = min(h, 64)
    size = min(n, 256)
    values = {k: v.to(device) for k, v in data.items()}
    prev = values["action"]
    values["prev"] = torch.cat([torch.zeros_like(prev[:, :1]), prev], dim=1)
    gen = torch.Generator(device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    t0 = time.monotonic()
    checkpoint = dest.with_suffix(".resume.pt")
    start, progress = 0, []
    if checkpoint.exists():
        old = load(checkpoint)
        if old["spec"] != spec:
            raise ValueError("Different resume protocol")
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        start, progress = old["step"], old["progress"]
    for t in range(start, updates):
        gen.manual_seed(8_000_000+seed*10000+t)
        i = torch.randint(n, (size, 1), generator=gen, device=device)
        j = torch.randint(h-length+1, (size, 1), generator=gen, device=device)
        j = j + torch.arange(length, device=device)
        y, prior, z, target, mask_train = (values[k][i, j] for k in ("clean", "prev", "z", "work", "valid"))
        mask_train = mask_train.float()
        # Draw the entire sensor and minibatch stream independently of network shape.
        misses = torch.rand(size, 1, 1, generator=gen, device=device)
        probability = torch.where(misses < .25, .35, 0.)
        mask = (torch.rand(y.shape, generator=gen, device=device) >= probability).float()
        y = y + noise*torch.randn(y.shape, generator=gen, device=device)
        last_y = torch.cat((torch.zeros_like(y[:, :1]), y[:, :-1]), dim=1)
        last_m = torch.cat((torch.zeros_like(mask[:, :1]), mask[:, :-1]), dim=1)
        prior[:, 0] = 0.
        if coverage == "noact":
            prior.zero_()
        pred, act, _ = net(y, last_y, mask, last_m, prior)
        result = losses(net, pred, act, z, target, mask_train, objective)
        opt.param_groups[0]["lr"] = .003*(.1 + .45*(1.+math.cos(math.pi*t/updates)))
        opt.zero_grad(set_to_none=True)
        result[0].backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if t % 50 == 0 or t+1 == updates:
            row = dict(step=t+1, loss=float(result[0].detach()), state=float(result[1].detach()),
                       regret=float(result[2].detach()), grad=float(norm))
            if not all(math.isfinite(v) for v in row.values()):
                raise FloatingPointError("Nonfinite observer training")
            progress.append(row)
            print(objective, coverage, row, time.monotonic()-t0, flush=True)
        if (t+1) % 200 == 0 and t+1 != updates:
            atomic(checkpoint, dict(spec=spec, step=t+1, model=net.state_dict(),
                                    optimizer=opt.state_dict(), progress=progress))
    model = net.cpu().state_dict()
    info = dict(**spec, state_id=ident(hashes(model)), rows=int(valid.sum()), n=n, horizon=h-1,
                hardware=name, path=str(dest), final=progress[-1], level=float(net.level),
                increment=float(net.increment), target=float(net.target),
                max_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0)
    atomic(dest, dict(model=model, summary=info, progress=progress, sizes=(inp, read, m)))
    return info


def restore_observer(env, ds, seed, objective, coverage, sensors="default", device="cpu"):
    p = observer_path(env, ds, seed, objective, coverage, sensors)
    obj = load(p)
    net = Observer(*obj["sizes"])
    net.load_state_dict(obj["model"])
    if ident(hashes(net.state_dict())) != obj["summary"]["state_id"]:
        raise ValueError("Damaged observer")
    return net.to(device).eval().requires_grad_(False), obj["summary"]
