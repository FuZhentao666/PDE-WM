"""KS development experiments in the kernel of the physical actuator readout."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .wave10.bank import case, energy, step
from .wave10.common import ROOT, atomic, environment, hashes, ident, load, restore, tensor_id
from .wave10.experiment import observation, simulate
from .wave10.filters import FrozenFilter, projections
from .wave10.observer import Causal, restore_observer
from .wave10.physical import maps
from .wave10.telemetry import summarize

STUDY = ROOT.parent / "wave10_kernel"
DATASETS = (42, 202709)
LABELS = (101, 102, 103)
TREATMENTS = ("zero", "reflect", "shadow", "oracle")


def readout_inverse(w):
    w64 = w.double()
    if not torch.isfinite(w64).all() or torch.linalg.matrix_rank(w64) != w.shape[1]:
        raise ValueError("The actuator readout must have full column rank")
    return torch.linalg.pinv(w64)


def intervene(treatment, z, p, w, embed, complement=None):
    """Keep z @ w fixed. Use an explicit form that preserves the operation order."""
    if treatment == "zero":
        return p @ embed
    if treatment == "reflect":
        return 2. * (p @ embed) - z
    if treatment in ("oracle", "shadow") and complement is not None:
        return complement + (p - complement @ w) @ embed
    raise ValueError("Missing or unknown complement")


class ReplayTruth:
    """Privileged diagnostic only. Does not call a policy or read future data."""

    def __init__(self, model, bank):
        self.model, self.bank = model, bank
        self.u = bank["initial"].clone()
        self.pde = environment(bank["meta"], bank["refine"])
        if bank["forcing"] is not None:
            raise ValueError("This control assumes the stationary KS experiment")
        self.field = []

    @torch.no_grad()
    def update(self, k, y, mask, previous):
        if k:
            self.u = step(self.pde, self.u, previous, None, self.bank["param"])
            self.field.append(energy(self.u))
        y2, m2 = observation(self.pde, self.u, self.bank, k)
        same(y2, y)
        same(m2, mask)
        return self.model.encode_privileged(self.u)


def same(a, b):
    torch.testing.assert_close(a, b, atol=0., rtol=0., equal_nan=True)


class Intervention:
    """Plug directly into the existing observer branch and reuse the original MPC."""

    def __init__(self, net, treatment, *, shadow=None, oracle=None):
        if treatment not in TREATMENTS:
            raise ValueError(treatment)
        if (treatment == "oracle") != (oracle is not None) or (treatment == "shadow") != (shadow is not None):
            raise ValueError("Unexpected information channel")
        self.observer, self.causal = net, Causal(net)
        self.shadow, self.oracle = shadow, oracle
        self.treatment = treatment
        self.embed = readout_inverse(net.direction).float()
        self.raw, self.readout, self.extra = [], [], []

    @torch.no_grad()
    def update(self, k, y, mask, previous):
        z, p = self.causal.update(k, y, mask, previous)
        v = None
        if self.shadow is not None:
            v, _ = self.shadow.update(k, y, mask, previous)
        if self.oracle is not None:
            v = self.oracle.update(k, y, mask, previous)
        out = intervene(self.treatment, z, p, self.observer.direction, self.embed, v)
        self.raw.append(z)
        self.readout.append(p)
        if v is not None:
            self.extra.append(v)
        return out, p

    def history(self, trace):
        n = trace["action"].shape[1]
        history = {"raw": torch.stack(self.raw[:n], 1), "readout": torch.stack(self.readout[:n], 1)}
        if self.extra:
            history["complement"] = torch.stack(self.extra[:n], 1)
        if self.oracle is not None:
            if len(self.oracle.field) == n-1:
                self.oracle.field.append(energy(step(self.oracle.pde, self.oracle.u,
                                                    trace["action"][:, -1], None, self.oracle.bank["param"])))
            same(torch.stack(self.oracle.field, 1), trace["field"])
        return history


def parent(cfg):
    base = ROOT/"jobs"/cfg["experiment_id"]
    status = json.loads((base/"status.json").read_text(encoding="utf-8"))
    if status["configuration"] != cfg or status["status"] != "complete":
        raise ValueError("KS parent has changed")
    return status


def restore_pair(c, bank):
    ds = c["ds"]
    if ds not in DATASETS or c["env"] != "ks" or c["observer_seed"] not in LABELS:
        raise ValueError("Development only")
    model, summary, path = restore("ks", ds, c["method"], c["seed"])
    net, info = restore_observer("ks", ds, c["observer_seed"], c["objective"], "extended")
    identity = dict(checkpoint_state=ident(hashes(model.state_dict())), anchor_id=summary["anchor_id"],
                    filter_id=ident(hashes(model.belief_filter.state_dict())), selected_epoch=summary["best_epoch"],
                    pair_id=bank["pair_id"], input_id=bank["input_id"])
    if info["anchor_id"] != identity["anchor_id"]:
        raise ValueError("Different POD")
    for ref in c["parents"]:
        m = parent(ref)["metrics"]
        if not all(m[k] == v for k, v in identity.items()):
            raise ValueError("Input, estimator or checkpoint mismatch")
        if any(m["observer"][k] != info[k] for k in ("state_id", "anchor_id", "stream_id")):
            raise ValueError("Changed training or observer")
    w = model.pod_basis.T @ maps(environment(bank["meta"]))[0]
    torch.testing.assert_close(net.direction, w, atol=1e-5, rtol=1e-5)
    return model, net, dict(**identity, observer=info, checkpoint=str(path))


def run(out, c):
    bank = case("ks", c["ds"], "stationary", n=64, horizon=500)
    model, net, identity = restore_pair(c, bank)
    t = c["treatment"]
    oracle = ReplayTruth(model, bank) if t == "oracle" else None
    shadow = FrozenFilter(model) if t == "shadow" else None
    ctrl = Intervention(net, t, shadow=shadow, oracle=oracle)
    tr, _ = simulate(bank, model, mode="observer", steps=6, length=6, detail=True, observer=ctrl)
    history = ctrl.history(tr)
    m = summarize(tr, bank)
    m.update(identity)
    m.update(action_sha256=tensor_id(tr["action"]), treatment=t,
             history_sha256=ident(hashes(history)), trace_sha256=ident(hashes(tr)))
    atomic(out/"trace.pt", dict(trace=tr, history=history, input_id=bank["input_id"], pair_id=bank["pair_id"],
                                 offset=0))
    return m


def plan_cost(pde, initial, basis, dz, plan, param):
    """Physical squared-field cost with the same additive action charge and mean over time."""
    u = initial + (dz @ basis.T).reshape_as(initial)
    costs = []
    for a in plan.unbind(1):
        u = step(pde, u, a, None, param)
        costs.append(u.square().flatten(1).mean(-1) + .01*a.square().mean(-1))
    return torch.stack(costs, 1).mean(1)


def mixed_response(pde, initial, basis, horizon, param=None):
    """All per-start derivatives. No cross-sample operations in the physical solver."""
    n, d = len(initial), basis.shape[1]
    z = initial.new_zeros((n, d), requires_grad=True)
    a = initial.new_zeros((n, horizon, pde.action_dim), requires_grad=True)
    cost = plan_cost(pde, initial, basis, z, a, param)
    grad = torch.autograd.grad(cost.sum(), a, create_graph=True)[0]
    rows = []
    for row in grad.flatten(1).unbind(1):
        rows.append(torch.autograd.grad(row.sum(), z, retain_graph=True)[0])
    return torch.stack(rows, 1)


def difference(pde, initial, basis, horizon, param, response, eps=2.e-4):
    """Centered four-corner differences along deterministic unit directions, per start."""
    d = basis.shape[-1]
    z = torch.arange(1, len(initial)*d+1, dtype=initial.dtype).sin().view(len(initial), d)
    z = torch.nn.functional.normalize(z, dim=1)
    a = torch.arange(len(initial)*horizon*pde.action_dim, dtype=initial.dtype).cos().view(len(initial), -1)
    a = torch.nn.functional.normalize(a, dim=1)
    target = torch.einsum("bm,bmd,bd->b", a, response, z)
    a = a.view(len(initial), horizon, -1)
    val = sum(i*j*plan_cost(pde, initial, basis, (i*eps)*z, (j*eps)*a, param)
              for i in (-1, 1) for j in (-1, 1))/(4*eps*eps)
    return torch.stack((val, target), 1)


def sensitivity(out, c):
    ds = c["ds"]
    if ds not in DATASETS or c["env"] != "ks":
        raise ValueError("Use only KS development inputs")
    bank = case("ks", ds, "stationary", n=64, horizon=500)
    model, summary, path = restore("ks", ds, "linear", 42)
    pde = environment(bank["meta"], bank["refine"])
    basis = model.pod_basis
    w = (basis.T @ maps(pde)[0]).double()
    pde = pde.double()
    basis = basis.double()
    f = model.belief_filter
    a, b = f.a_lin.double(), f.b_lin.double()
    results = dict(w=w, a=a, b=b, basis=basis)
    for h in (1, 6):
        print("Mixed derivative", ds, h, flush=True)
        results[f"linear{h}"] = (2./h)*projections(dict(a_lin=a, b_lin=b), h)
        u = bank["initial"].double()
        truth = mixed_response(pde, u, basis, h, bank["param"])
        results[f"physical{h}"] = truth
        results[f"checks{h}"] = difference(pde, u, basis, h, bank["param"], truth)
    atomic(out/"response.pt", results)
    return dict(pair_id=bank["pair_id"], input_id=bank["input_id"], checkpoint=str(path),
                anchor_id=summary["anchor_id"], checkpoint_state=ident(hashes(model.state_dict())),
                response_sha256=ident(hashes(results)))
