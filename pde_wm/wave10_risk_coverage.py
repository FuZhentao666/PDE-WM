"""All-date pulse labels on paired raw and independently rerun feedback paths.

The simulator holds one live zero continuation per *nonzero menu slot* and
origin. At the next decision the previously chosen slot supplies the exact
zero comparator. Decisions never read the replay bank or its accumulated costs.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import torch

from pde_wm import wave10_risk_control as control
from pde_wm import wave10_risk_heads as heads
from pde_wm import wave10_risk_panels as panel
from pde_wm.wave10_risk_io import read


ARMS = ("raw", "bare", "gate")
SCENARIOS = (("turb", "base"), ("jets", "base"), ("turb", "hold"))
WIDTH = 2048
K = 5


def config(group):
    if group not in ("covtrial", "coverage"):
        raise ValueError(group)
    short = group == "covtrial"
    jobs = []
    for j in range(1 if short else 3):
        for env, variant in SCENARIOS:
            # Same physical starts across C/D and Turb base/hold within a fit.
            seed = 512381009+5003*int(short)+239*j+1000003*(env == "jets")
            for name in ("contrast", "direct"):
                jobs.append(dict(stage="coverage", horizon=20 if short else 500, n=2 if short else 1,
                                 scheme="low", env=env, fit=j, initial=seed, noise=seed+20000023,
                                 proposal=name, variant=variant, arms=list(ARMS),
                                 models=str(control.MODELS), max_batch=WIDTH))
    return jobs


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _get_models(c, p, device):
    path = Path(c["models"])
    tag = c["env"]+"_"+c["proposal"]
    models, rule, evidence = heads.restore(path, tag, device, calibrated=True)
    train = read(path/"models.json")[tag]
    cal = read(path/"calibration.json")[tag]
    cert = cal["estimates"]["ridge_size"]
    _need(cert["n"] == cert["groups"] == 192 and cert["rank"] == 174
          and cert["alpha"] == heads.ALPHA and cert["rows"] == 192*len(panel.DATES),
          "Wrong calibration population")
    sets = [set(v) for v in (train["starts"], cal["starts"], p.proof["starts"])]
    _need(list(map(len, sets)) == [192, 192, p.n] and len(set.union(*sets)) == 384+p.n,
          "Repeated training, calibration or coverage start")
    return models, rule, dict(**evidence, certificate=cert)


def _take(x, code):
    return x.gather(-1, code[..., None]).squeeze(-1)


class _Bank:
    """One zero reference plus four new pulse continuations per history per step."""

    def __init__(self, p, max_batch):
        self.p = p
        self.b, self.n = len(ARMS), p.n
        self.width = max_batch//p.n
        _need(self.width >= 1, "One chunk must hold at least one complete start group")
        self.slots = (K-1)*self.b
        count = 1+p.h*self.slots
        self.state = p.init.new_empty(count, *p.init.shape)
        self.state[0].copy_(p.init)
        self.energy = p.initial.new_empty(count, p.n)
        self.total = p.initial.new_zeros(count, p.n)
        self.defect = torch.zeros_like(self.total)
        self.source = torch.zeros((count, p.n), device=p.init.device, dtype=torch.long)
        self.start = torch.arange(p.n, device=p.init.device)
        self.chosen = self.source.new_zeros((self.b, p.n))
        self.offset = torch.arange(self.b, device=p.init.device)[:, None]*(K-1)
        self.next = 1
        self.steps = 0

    def reached(self):
        return self.state[self.chosen, self.start].flatten(0, 1)

    def _advance(self, t, lo, hi, incoming, push):
        p, n = self.p, self.n
        force = p.force[t].repeat(hi-lo, 1, 1)
        if hi > incoming:
            left = max(lo, incoming)
            force[(left-lo)*n:] += push[(left-incoming)*n:(hi-incoming)*n]
        block = self.state[lo:hi]
        block.copy_(p.advance(block.flatten(0, 1), force).view_as(block))
        self.steps += (hi-lo)*n
        # Source rows precede their children. Ascending chunks guarantee that
        # both sides have reached the same physical successor before scoring.
        src = self.source[lo:hi]
        base = self.state[src, self.start]
        d = block-base
        a = 2*p.op.weight*(d.real*base.real+d.imag*base.imag)
        q = p.op.weight*(d.real.square()+d.imag.square())
        diff = a.sum((-2, -1))+q.sum((-2, -1))
        energy = p.op.energy(block)[0]
        self.energy[lo:hi] = energy
        gap = energy-self.energy[src, self.start]
        ratio = (gap-diff).abs()/(1.e-9+2.e-10*gap.abs())
        self.defect[lo:hi] = torch.maximum(self.defect[lo:hi], ratio)
        self.total[lo:hi] += diff

    def _menu(self, field, first, stop, zero):
        children = field[first:stop].view(self.b, K-1, self.n).transpose(1, 2)
        return torch.cat((zero[..., None], children), -1)

    def step(self, t, menu, code):
        first = self.next
        stop = first+self.slots
        _need(first == 1+t*self.slots and stop <= len(self.state), "Wrong pulse clock")
        # Clone the reached states BEFORE advancing the bank in place.
        fresh = self.state[first:stop].view(self.b, K-1, *self.p.init.shape)
        fresh.copy_(self.state[self.chosen, self.start][:, None])
        self.source[first:stop].view(self.b, K-1, self.n).copy_(self.chosen[:, None])
        push = self.p.force_action(menu[..., 1:, :].transpose(1, 2))
        for lo in range(0, stop, self.width):
            self._advance(t, lo, min(lo+self.width, stop), first, push)
        local = self._menu(self.energy, first, stop, self.energy[self.chosen, self.start])
        delta = self._menu(self.total, first, stop, torch.zeros_like(local[..., 0]))
        self.chosen = torch.where(code > 0, first+self.offset+code-1, self.chosen)
        self.next = stop
        return local, delta, self.energy[0].clone()

    def finish(self):
        _need(self.next == len(self.state), "Incomplete zero continuation")
        def menu(x):
            slots = x[1:].view(self.p.h, self.b, K-1, self.n).transpose(-1, -2)
            return torch.cat((torch.zeros_like(slots[..., :1]), slots), -1)
        return menu(self.total), menu(self.defect)


def _decide(c, p, t, states, previous, history, models, rule):
    """Sensor policies only. No privileged rollout or future disturbance argument."""
    b, n, h = len(ARMS), p.n, p.h
    reader = p.readers[c["proposal"]]
    field = p.op.physical(states)[:, ::p.g//64, ::p.g//64].float()
    y = field[:, p.sites[:, 0], p.sites[:, 1]]+p.noise[t].repeat(b, 1)
    z, d = reader.update(t, y, torch.ones_like(y), previous)
    mon = torch.cat((z, d, reader.memory[0]), -1)
    bad = ~torch.isfinite(mon).all(-1) | ~torch.isfinite(y).all(-1)
    latent = bad | (mon.abs() > 100).any(-1)
    prop = torch.where(bad[:, None], 0., -.25*d.clamp(-1.2, 1.2)).double().view(b, n, 8)
    u = prop[:, :, None]*p.scales[:, None]
    x = heads.canonical(panel.features(y, previous, z, d, t, h, history), y.shape[-1]).view(b, n, -1)
    # Both scores are evaluated on every reached history. Only the named policy
    # commits the command. This also supplies the ex-post raw-history comparison.
    def choose(name):
        trials = [control.choose_gate(name, x[j], u[j], h-t, models, rule) for j in range(b)]
        return tuple(torch.stack(q) for q in zip(*trials, strict=True))
    _, bare, bare_ok, pred = choose("bare")
    _, gate, gate_ok, upper = choose("gate")
    code = torch.stack((torch.full_like(bare[0], K-1), bare[1], gate[2]))
    ok = torch.stack((torch.ones_like(bare_ok[0]), bare_ok[1], gate_ok[2]))
    action = prop*(code[..., None].double()/4.)
    ok = ok & torch.isfinite(action).all(-1) & (action.abs() <= .30000002).all(-1)
    code = torch.where(ok, code, 0)
    action = torch.where(ok[..., None], action, 0.)
    return u, dict(y=y.view(b, n, -1), x=x, proposal=prop, action=action, code=code,
                   pred=pred, upper=upper, gate_code=gate, bare_code=bare,
                   gate_ok=gate_ok, bare_ok=bare_ok, solve_bad=~ok, latent=latent.view(b, n),
                   bad=bad.view(b, n) | ~ok)


@torch.no_grad()
def execute(c, device="cuda"):
    _need(tuple(c["arms"]) == ARMS and c["proposal"] in ("contrast", "direct")
          and c["horizon"] in (20, 500), "Unknown coverage protocol")
    p = panel.Panel(c, device)
    models, rule, source = _get_models(c, p, device)
    q = float(rule["ridge_size"])
    _need(q >= 0., "Negative or missing calibration margin")
    h, n = p.h, p.n
    bank = _Bank(p, c["max_batch"])
    previous = torch.zeros(len(ARMS)*n, 8, device=device)
    threshold = 100*p.initial.clamp_min(1.)
    rows, history = [], []
    start = time.monotonic()
    for t in range(h):
        u, row = _decide(c, p, t, bank.reached(), previous, history, models, rule)
        local, first, zero = bank.step(t, u, row["code"])
        energy = _take(local, row["code"])
        fee = .01*row["action"].square().mean(-1)
        price = .01*u.square().mean(-1)
        row.update(local=local, first_delta=first, price=price, fee=fee, energy=energy, cost=energy+fee, zero=zero,
                   physical=(energy > threshold) | ~torch.isfinite(energy),
                   reference=(zero > threshold) | ~torch.isfinite(zero))
        row["bad"] |= ~torch.isfinite(row["cost"])
        rows.append(row)
        previous = row["action"].flatten(0, 1).float()
        if (t+1)%20 == 0 or t+1 == h:
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize()
            print("step", t+1, "periods", bank.steps, "seconds", round(time.monotonic()-start, 3),
                  flush=True)
    r = {k: torch.stack([q[k] for q in rows]).cpu() for k in rows[0]}
    total, defect = bank.finish()
    total = total.cpu()
    r["S"] = -r["first_delta"]-r["price"]
    r["D"] = total+r["price"]
    r["T"] = total-r["first_delta"]
    r["defect"] = defect.cpu()
    r["initial"] = p.initial.cpu()
    r["positions"] = torch.tensor([i-1 for i in panel.DATES if i <= h])
    r["margin"] = torch.tensor(q, dtype=torch.float64)
    _need(bank.steps == n*(h+2*len(ARMS)*h*(h+1)), "Wrong solver call count")
    info = dict(**p.info, arms=list(ARMS), estimates=source, period_steps=bank.steps,
                peak_branch_rows=len(bank.state)*n, seconds=time.monotonic()-start,
                dates=(r["positions"]+1).tolist(), finite_margin=math.isfinite(q))
    report = audit(c, r)
    r.update(report.pop("arrays"))
    return r, dict(**info, **report)


def _close(a, b, why, atol=1.e-10, rtol=2.e-10):
    _need(torch.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True), why)


def _check(c, r):
    h, b, n = c["horizon"], len(ARMS), c["n"]
    _need(tuple(c["arms"]) == ARMS and r["D"].shape == (h, b, n, K)
          and r["zero"].shape == (h, n) and r["action"].shape == (h, b, n, 8),
          "Wrong assignment or decision axes")
    _need(r["positions"].tolist() == [q-1 for q in panel.DATES if q <= h], "Wrong snapshot dates")
    _need(r["margin"].ndim == 0 and r["margin"] >= 0., "Bad margin")
    for k in ("S", "T", "pred", "upper", "local", "defect"):
        _need(r[k].shape == r["D"].shape, "Wrong menu shape "+k)
    # Verify the four causal frames including the command that actually ran.
    y, x, act = r["y"], r["x"], r["action"]
    _close(y[0], y[0, :1].expand_as(y[0]), "Initial observations differ")
    previous = torch.cat((torch.zeros_like(act[:1]), act[:-1])).float()
    entry = torch.cat((y, previous), -1).double()
    padded = torch.cat((torch.zeros_like(entry[:3]), entry))
    _close(x[..., :-9], torch.cat([padded[i:h+i] for i in range(4)], -1), "Noncausal frames")
    left = torch.arange(h, 0, -1, dtype=torch.float64).view(h, 1, 1, 1)
    _close(x[..., -1:], (left/h).expand(h, b, n, 1), "Wrong remaining time")
    proposed = (-.25*x[..., -9:-1].float().clamp(-1.2, 1.2)).double()
    _close(r["proposal"][~r["bad"]], proposed[~r["bad"]], "Wrong candidate clock")
    menu = r["proposal"][..., None, :]*x.new_tensor(panel.SCALES)[:, None]
    scale = heads.size(menu, left)
    upper = r["pred"]+r["margin"]*scale
    upper[..., 0] = 0.
    _close(r["upper"], upper, "Wrong calibration scale")
    pred_ok = torch.isfinite(r["pred"]).all(-1) & (r["pred"][..., 0] == 0.)
    for name, score in (("bare", r["pred"]), ("gate", r["upper"])):
        ok = pred_ok
        if name == "gate" and torch.isfinite(r["margin"]):
            ok = ok & torch.isfinite(score).all(-1)
        _need(torch.equal(r[name+"_ok"], ok), "Invalid score flags")
        _need(torch.equal(r[name+"_code"], torch.where(ok, score.argmin(-1), 0)), "Wrong "+name+" choice")
    expected = torch.stack((torch.full_like(r["code"][:, 0], K-1),
                            r["bare_code"][:, 1], r["gate_code"][:, 2]), 1)
    ready = torch.stack((torch.ones_like(r["bare_ok"][:, 0]),
                         r["bare_ok"][:, 1], r["gate_ok"][:, 2]), 1)
    proposed_action = r["proposal"]*(expected[..., None].double()/4.)
    ready &= torch.isfinite(proposed_action).all(-1) & (proposed_action.abs() <= .30000002).all(-1)
    _need(torch.equal(~r["solve_bad"], ready), "Wrong solve flags")
    _need((r["bad"] | (ready & torch.isfinite(r["cost"]))).all(), "Missing invalid decision flags")
    _need(torch.equal(r["code"], torch.where(ready, expected, 0)), "Wrong applied decision")
    _close(act, r["proposal"]*(r["code"][..., None].double()/4.), "Wrong actual command")
    _need((act.abs() <= .30000002).all(), "Command exceeds cap")
    price = .01*menu.square().mean(-1)
    _close(r["price"], price, "Wrong menu fee")
    _close(r["fee"], .01*act.square().mean(-1), "Wrong action fee")
    _close(r["energy"], _take(r["local"], r["code"]), "Wrong successor")
    _close(r["cost"], r["energy"]+r["fee"], "Wrong stage charge")
    _close(-r["S"], r["local"]-r["local"][..., :1]+price, "Wrong local savings", 1.e-9)
    _close(r["D"], r["T"]-r["S"], "Wrong net label")
    _need(not r["T"][-1][torch.isfinite(r["T"][-1])].any(), "Post-terminal charge")
    for k in ("S", "T", "D", "upper"):
        _need(not r[k][..., 0].any(), "Zero command has nonzero "+k)
    ratios = r["defect"][torch.isfinite(r["defect"])]
    _need(((ratios >= 0.) & (ratios <= 1.)).all(), "Paired field identity failed")
    for key, charge in (("physical", r["energy"]), ("reference", r["zero"])):
        _need(torch.equal(r[key], (charge > 100*r["initial"].clamp_min(1.)) | ~torch.isfinite(charge)),
              "Wrong alarm threshold")
    return scale


def _scope(which, r, valid, covered, applied, scale):
    """Every entry has axes (history, start). Invalid rows count against coverage."""
    point = covered[which]
    joint = point.all(-1)
    indices = r["code"][which]
    normalized = ((r["D"][which]-r["pred"][which])/scale[which])[..., 1:]
    score = normalized.clamp_min(0.).amax((0, 3))
    ready = valid[which]
    dates = which[:, None, None]+1
    first = torch.where(joint, len(valid)+1, dates).amin(0)
    return dict(simultaneous=joint.all(0), invalid=(~ready).sum(0), first_miss=first,
                pointwise=point.double().mean((0, 3)), nonzero_slots=point[..., 1:].double().mean((0, 3)),
                menu_rate=joint.double().mean(0), full_action=point[..., -1].all(0),
                selected=_take(point, indices).all(0), offline_gate=_take(point, r["gate_code"][which]).all(0),
                applied=applied[which].all(0), worst_score=torch.where(ready.all(0), score, torch.inf))


def _masked(value, valid):
    return torch.where(valid, value, torch.nan)


def _bounds(r, y, u, valid):
    """Check the telescoping identity and charge only positive residual excesses."""
    h = len(y)
    reference = r["zero"].sum(0).expand(y.shape[1:])
    cost = r["cost"].sum(0)
    signed = (r["cost"]-r["zero"][:, None]).sum(0)
    path_ok = (~r["bad"].any(0) & torch.isfinite(cost) & torch.isfinite(reference)
               & torch.isfinite(signed))
    gain_ok = path_ok & (reference > 0.)
    tree_ok = path_ok & torch.isfinite(y).all(0)
    net = y.sum(0)
    _close(net[tree_ok], signed[tree_ok], "Policy difference does not telescope", 2.e-8)
    ok = tree_ok & valid.all(0)
    # For raw, the calibrated bound is a diagnostic only. For bare, its
    # operational cutoff uses no residual margin. Gate uses the calibrated one.
    constrained = ok.clone()
    constrained[0] = False
    _need((u[:, constrained] <= 0.).all(), "Gate allowed positive forecast")
    shortfall = (y-u).clamp_min(0.)
    bound = u.sum(0)
    violation = shortfall.sum(0)
    limit = bound+violation
    _need((signed[ok] <= limit[ok]+2.e-8+2.e-10*signed[ok].abs()).all(), "Broken cumulative bound")
    active = r["action"].abs().amax(-1) > 0.
    alarm = (r["latent"] | r["physical"] | r["reference"][:, None]).any(0)
    return dict(J=cost, J0=reference, signed=signed, gain=_masked(-100*signed/reference, gain_ok),
                path_valid=gain_ok, tree_valid=tree_ok, complete=ok, alarm=alarm,
                nonzero=active.sum(0), inactive=~active.any(0), all_rejected=(r["code"] == 0).all(0),
                accepted=(r["code"] > 0).sum(0),
                effort=r["fee"].sum(0), rms=r["action"].square().mean((0, 3)).sqrt(),
                unsafe=(active & (y > 0.) & valid).sum(0),
                violations=((y > u) & valid).sum(0), misses=((y > u) | ~valid).sum(0),
                sum_D=_masked(net, tree_ok), identity_error=_masked(net-signed, tree_ok),
                sum_upper=_masked(bound, ok), sum_violation=_masked(violation, ok),
                limit=_masked(limit, ok), slack=_masked(limit-signed, ok),
                frequency=active.double().sum(0)/h)


def _pairs(r, stats, valid):
    """Ex-post raw-history screens and actual reruns. Rows are bare, gate."""
    raw = valid[:, 0]
    indices = torch.stack((r["bare_code"][:, 0], r["gate_code"][:, 0]), dim=1)
    def logged(a):
        return a[:, :1].expand(-1, 2, -1, -1)
    y = _take(logged(r["D"]), indices)
    u = _take(torch.stack((r["pred"][:, 0], r["upper"][:, 0]), dim=1), indices)
    ready = (raw.all(0) & stats["path_valid"][0]).expand(2, -1)
    good = ready & stats["complete"][1:] & stats["path_valid"][1:]
    proxy = _masked(y.sum(0), ready)
    actual = stats["signed"][1:]
    return dict(valid=good, offline_D=proxy, offline_gain_proxy=-100*proxy/stats["J0"][1:],
                offline_violation=_masked((y-u).clamp_min(0.).sum(0), ready),
                offline_accepted=(indices > 0).sum(0), closed_accepted=stats["accepted"][1:],
                closed_D=actual, closed_gain=stats["gain"][1:], closed_violation=stats["sum_violation"][1:],
                raw_gain=stats["gain"][:1].expand(2, -1),
                sign_change=_masked(((proxy > 0.) != (actual > 0.)).double(), good))


def _mean(x):
    return float(x.double().mean()) if torch.isfinite(x).all() else None


def audit(c, r):
    """Read-only CPU verification. Invalid paths remain in the assigned denominators."""
    scale = _check(c, r)
    h = len(r["D"])
    idx = r["positions"]
    dates = dict(single=torch.tensor([19]), dates=idx, full=torch.arange(h))
    clean = r["bad"].int().cumsum(0) == 0
    required = ("D", "S", "T", "defect", "local", "price", "first_delta")
    finite = torch.stack([torch.isfinite(r[k]).all(-1) for k in required]).all(0)
    valid = clean & finite & r["gate_ok"] & r["bare_ok"]
    covered = valid[..., None] & (r["D"] <= r["upper"])
    y = _take(r["D"], r["code"])
    u = _take(r["upper"], r["code"])
    u[:, 1] = _take(r["pred"][:, 1], r["code"][:, 1])
    stats = _bounds(r, y, u, valid)
    views = {key: _scope(pos, r, valid, covered, valid & (y <= u), scale) for key, pos in dates.items()}
    pairs = _pairs(r, stats, valid)
    snapshots = {k: r[k][idx] for k in ("S", "T", "D", "pred", "upper", "code", "gate_code", "bare_code")}
    results = {}
    for i, name in enumerate(ARMS):
        summary = {k: _mean(v[i]) for k, v in stats.items()}
        summary.update(invalid=int((~stats["path_valid"][i]).sum()),
                       invalid_labels=int((~valid[:, i]).sum()),
                       adverse=int(((stats["signed"][i] > 0.) & stats["path_valid"][i]).sum()),
                       coverage={key: {k: _mean(v[i]) for k, v in fields.items() if k != "first_miss"}
                                 for key, fields in views.items()})
        results[name] = summary
    snapshot_pairs = {name: {k: _mean(v[i]) for k, v in pairs.items()} for i, name in enumerate(ARMS[1:])}
    arrays = dict(stats=stats, pairs=pairs, snapshots=snapshots, coverage=views, menu_valid=valid,
                  covered=covered, applied_D=y, applied_upper=u, violation=(y-u).clamp_min(0.))
    return dict(results=results, comparison=snapshot_pairs, arrays=arrays)
