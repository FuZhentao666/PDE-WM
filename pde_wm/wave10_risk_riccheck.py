"""Jets development audit. Replay paid commands before independent refined feedback.

The released 64^2 / 10-substep trajectories are the only nominal reference.
Never continue a source failure using commands from the fallback tail.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from pde_wm import wave10_risk_control as control, wave10_risk_panels as panel
from pde_wm.wave10.common import tensor_id
from pde_wm.wave10_risk_io import ROOT, digest, entries, read, records
from pde_wm.wave10_risk_planning import LQPlan

REVISION = "7b60c2699f5a6673b289f51642f2a934ce8f8f94"
SOURCE = ROOT/"v3/planning"
ARMS = ("joint_riccati_4", "pulse_riccati_4", "joint_zero_4")
GRIDS = {"g128s40": (128, 40), "g128s20": (128, 20),
         "g64s40": (64, 40), "g64s20": (64, 20)}
# Released Jets receipts in fit order. These also fix the actual command sequences.
PINS = (
    ("f71d9ff5308cf6ff3a80d8d6034029381b18f8147a7069295a5be92df3ccd2c7",
     "f340f56e2ebcd65fb0f52197e2954e27e24caac05297d03628d70119e873e77f"),
    ("e992fc74eaa78d0433a7a19f72a7296c6964c438a68bfe309ae9c01f59ed2d5f",
     "392b7da43a167de47088655fcf39d8df82a8241c19f296b8d0888f25f641f052"),
    ("7971e7dc602f53132e88e027dbda13e1a7839d0b7aa4a0ef74c378b16e6439aa",
     "e5d31f45802d19bb432247be7259aedd11aa46d3d0cc49851cf63ebaad215036"),
)
SOURCE_FIELDS = ("action", "energy", "fee", "cost", "y", "physical", "latent", "bad", "solve_bad", "bad_iter")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _parents():
    return [dict(c, models=str(c["models"]).replace(chr(92), "/"))
            for c in control.config("planning") if c["env"] == "jets"]


def config(group):
    """A trial uses the first 20 periods and 16 starts of the actual H500 inputs."""
    _require(group in ("rictrial", "riccheck"), "Unknown refinement group")
    trial = group == "rictrial"
    return [dict(src, stage="riccheck", scheme=key, arms=list(ARMS), horizon=20 if trial else 500,
                 n=16 if trial else 64, clock=500, source_revision=REVISION, source_id=digest(src),
                 source_records=PINS[src["fit"]][0], source_summary=PINS[src["fit"]][1])
            for key in GRIDS for src in _parents() if not trial or src["fit"] == 0]


def settings(key):
    grid, steps = GRIDS[key]
    spec = panel.v.settings("jets", "low" if grid == 64 else "wide")
    return dict(spec, substeps=steps, dt=spec["period"]/steps)


def extract(c, src, raw):
    """Take an explicit policy/time/start slice after loading the full source."""
    h, n = c["horizon"], c["n"]
    idx = [src["arms"].index(name) for name in ARMS]
    out = {k: raw[k][:h, idx, :n].contiguous() for k in SOURCE_FIELDS}
    out.update(initial=raw["initial"][:n].clone(), zero=raw["zero"][:h, :n].contiguous(),
               reference=raw["reference"][:h, :n].contiguous(),
               elapsed={k: raw["elapsed"][k][:h].clone() for k in ARMS})
    control.audit(c, out)
    _require(torch.equal(out["solve_bad"], out["bad_iter"] >= 0), "Invalid source solver receipt")
    _require((out["bad"] | (torch.isfinite(out["cost"]) & ~out["solve_bad"] &
                              torch.isfinite(out["y"]).all(-1))).all(), "Unreported source exception")
    return out


def released(c):
    """Validate the complete, already released group before choosing a fit."""
    jobs = entries(SOURCE, REVISION)
    jets = [job for job in jobs if job[0]["env"] == "jets"]
    _require(len(jobs) == 6 and [job[0] for job in jets] == _parents(), "Changed development roster")
    src, path, chain = jets[c["fit"]]
    pair = (chain[-1]["records"], chain[-1]["summary"])
    _require(pair == PINS[c["fit"]] and digest(src) == c["source_id"], "Changed source receipt")
    meta = read(path/"summary.json")
    _require(meta["arms"] == src["arms"], "Source arm order changed")
    old = extract(c, src, records(path))
    receipt = dict(group=str(SOURCE), revision=REVISION, job=path.parent.name, attempts=chain,
                   config=src, commands=tensor_id(old["action"]))
    return src, old, meta, receipt


def lift(x, grid):
    """Zero-pad only low-band inputs. Dynamic high modes remain on the new grid."""
    if grid == 64:
        return x
    k = panel.s.BASE_K
    return panel.s.embed(torch.cat((x[..., :k+1, :k+1], x[..., -k:, :k+1]), -2), grid)


class Refined:
    def __init__(self, c, source, old, meta, device):
        # Keep the original complete bank and its low-band input map, even for a prefix.
        p = self.source = panel.Panel(source, device)
        for k in ("solver", "source", "weights", "fit", "hashes"):
            _require(digest(p.info[k]) == digest(meta[k]), "Changed paired input or fit " + k)
        n = c["n"]
        self.spec = settings(c["scheme"])
        self.op = panel.r.Flow(self.spec, device, "base")
        self.grid = self.op.n
        self.init = lift(p.init[:n], self.grid)
        self.initial = self.op.energy(self.init)[0]
        self.threshold = 100*self.initial.clamp_min(1.)
        self.sites = p.sites*(self.grid//64)
        self.noise = p.noise[:c["horizon"], :n]
        _require(torch.allclose(self.initial.cpu(), old["initial"], rtol=2.e-12, atol=2.e-12),
                 "Different initial energy")
        frame = self.observe(0, self.init, torch.arange(n, device=device))
        _require(torch.allclose(frame.cpu(), old["y"][0, 0], rtol=3.e-6, atol=3.e-6),
                 "Different first observation")
        self.info = dict(p.info, solver=self.spec, source_solver=meta["solver"],
                         first_frame_error=float((frame.cpu()-old["y"][0, 0]).abs().max()),
                         grid_sites=tensor_id(self.sites), grid_initial=tensor_id(self.init))

    def observe(self, t, w, idx):
        field = self.op.physical(w).float()
        return field[:, self.sites[:, 0], self.sites[:, 1]] + self.noise[t, idx]

    def advance(self, w, force):
        return panel.margin.advance(self.op, w, lift(force, self.grid), self.spec["substeps"])

    def transport(self, w):
        """Local advection stiffness proxy at a decision, never an alarm criterion."""
        velocity = self.op.physical(self.op.ops[:2, None]*w[None])
        return velocity.abs().sum(0).amax((-2, -1)) * (self.op.k*self.op.dt)


def masks(old):
    """Include the triggering successor, exclude an invalid decision and every later one."""
    pre = old["solve_bad"] | ~torch.isfinite(old["y"]).all(-1) | ~torch.isfinite(old["action"]).all(-1)
    pre |= old["bad"] & torch.isfinite(old["cost"])
    failed = pre | old["bad"] | ~torch.isfinite(old["cost"])
    alarm = old["physical"] | old["latent"] | old["reference"][:, None]
    through = lambda flag: flag.long().cumsum(0) == flag.long()
    active = through(failed) & ~pre
    return active, active & through(alarm)

def replay(p, old, timings):
    """Compact the active rows monotonically. No continuation after the source stop."""
    active, strict = masks(old)
    h, b, n = active.shape
    device = p.init.device
    order = torch.argsort(active.sum(0).flatten(), descending=True, stable=True).to(device)
    counts = active.flatten(1).sum(1).tolist()
    cmd = old["action"].flatten(1, 2).to(device)
    w = p.init[order % n]
    values = {k: p.initial.new_full((h, b*n), torch.nan)
              for k in ("energy", "high", "fee", "transport")}
    values["action"] = cmd.new_full(cmd.shape, torch.nan)
    values["y"] = p.noise.new_full((h, b*n, p.noise.shape[-1]), torch.nan)
    started = time.monotonic()
    for t, count in enumerate(counts):
        if not count:
            break
        ev = timings.mark()
        idx = order[:count]
        starts = idx % n
        w = w[:count]
        a = cmd[t, idx]
        values["action"][t, idx] = a
        values["fee"][t, idx] = .01*a.square().mean(-1)
        values["y"][t, idx] = p.observe(t, w, starts)
        values["transport"][t, idx] = p.transport(w)
        w = p.advance(w, p.source.force[t, starts] + p.source.force_action(a))
        energy, high = p.op.energy(w)
        values["energy"][t, idx] = energy
        values["high"][t, idx] = high
        timings.done("replay", ev)
        if (t+1) % 25 == 0 or t+1 == h:
            if timings.gpu:
                torch.cuda.synchronize()
            print("replay", t+1, "live", count, "seconds", round(time.monotonic()-started, 3), flush=True)
    out = {k: v.reshape(h, b, n, *v.shape[2:]).cpu() for k, v in values.items()}
    paid = out["energy"] + out["fee"]
    alarm = (out["energy"] > p.threshold.cpu()) | ~torch.isfinite(out["energy"])
    out.update(active=active, strict=strict, cost=paid, physical=active & alarm,
               invalid=active & ~torch.isfinite(paid),
               y_error=(out["y"]-old["y"]).abs().amax(-1),
               energy_error=(out["energy"]-old["energy"]).abs())
    return out


def feedback(p, c, timings):
    """Start afresh. The controller never sees old trajectories or replay outcomes."""
    source = p.source
    n, h, b = c["n"], c["horizon"], len(ARMS)
    device = p.init.device
    plan = LQPlan.from_anchor(source.anchor, "jets", c["clock"], device)
    reader = source.readers[c["proposal"]]
    previous = torch.zeros(b*n, 8, device=device)
    w = p.init.repeat(b+1, 1, 1)
    starts = torch.arange(n, device=device).repeat(b)
    logs = []
    started = time.monotonic()
    for t in range(h):
        ev = timings.mark()
        y = p.observe(t, w[n:], starts)
        z, d = reader.update(t, y, torch.ones_like(y), previous)
        monitor = torch.cat((z, d, reader.memory[0]), -1)
        bad = ~torch.isfinite(monitor).all(-1) | ~torch.isfinite(y).all(-1)
        lat = bad | (monitor.abs() > 100).any(-1)
        z = z.view(b, n, -1)
        timings.done("observe", ev)
        chosen, items = [], []
        for j, name in enumerate(ARMS):
            ev = timings.mark()
            act, _, ok, gain, sol = control.plan_choice(
                name, plan, z[j], None, None, c["clock"]-t, c["steps"], None)
            ok = ok & torch.isfinite(act).all(-1) & (act.abs() <= .30000002).all(-1)
            chosen.append(torch.where(ok[:, None], act, 0.))
            items.append(dict(predicted_gain=gain, residual=sol.residual, gap=sol.gap,
                              bad_iter=sol.first_bad, solve_bad=~ok))
            timings.done(name, ev)
        ev = timings.mark()
        transport = p.transport(w).view(b+1, n)
        timings.done("diagnostic", ev)
        ev = timings.mark()
        action = torch.stack(chosen)
        previous = action.flatten(0, 1).float()
        force = source.force[t, :n].repeat(b+1, 1, 1)
        force[n:] += source.force_action(action)
        w = p.advance(w, force)
        energy, high = (x.view(b+1, n) for x in p.op.energy(w))
        zero, energy = energy[0], energy[1:]
        fee = .01*action.square().mean(-1)
        row = {k: torch.stack([r[k] for r in items]) for k in items[0]}
        row.update(cost=energy+fee, energy=energy, zero=zero, fee=fee, action=action,
                   y=y.view(b, n, -1), latent=lat.view(b, n), estimate_bad=bad.view(b, n),
                   monitor_max=monitor.abs().amax(-1).view(b, n),
                   physical=(energy > p.threshold) | ~torch.isfinite(energy),
                   reference=(zero > p.threshold) | ~torch.isfinite(zero),
                   bad=bad.view(b, n) | row["solve_bad"] | ~torch.isfinite(energy+fee),
                   transport=transport[1:], zero_transport=transport[0], high=high[1:], zero_high=high[0])
        logs.append(row)
        timings.done("advance", ev)
        if (t+1) % 25 == 0 or t+1 == h:
            if timings.gpu:
                torch.cuda.synchronize()
            print("feedback", t+1, "seconds", round(time.monotonic()-started, 3), flush=True)
    raw = {k: torch.stack([row[k] for row in logs]).cpu() for k in logs[0]}
    raw.update(initial=p.initial.cpu(), executed=raw["action"], remaining=c["clock"]-torch.arange(h))
    return raw, plan.diagnostics


def _part(raw, tag):
    return {k[len(tag):]: v for k, v in raw.items() if k.startswith(tag)}


def audit_replay(old, replayed, initial):
    active, strict = masks(old)
    _require(torch.equal(active, replayed["active"]) and torch.equal(strict, replayed["strict"]),
             "Replay changed its stop or omitted source rows")
    for k in ("action", "fee", "y", "energy", "cost", "high", "transport"):
        _require(torch.isnan(replayed[k][~active]).all(), "Unmasked replay continuation " + k)
    _require(torch.equal(replayed["action"][active], old["action"][active]), "Replay changed a command")
    torch.testing.assert_close(replayed["fee"][active], old["fee"][active], rtol=1.e-12, atol=1.e-15)
    torch.testing.assert_close(replayed["cost"], replayed["energy"] + replayed["fee"], equal_nan=True)
    for k, err in (("energy", "energy_error"), ("y", "y_error")):
        delta = (replayed[k]-old[k]).abs()
        torch.testing.assert_close(replayed[err], delta.amax(-1) if k == "y" else delta, equal_nan=True)
    physical = (replayed["energy"] > 100*initial.clamp_min(1.)) | ~torch.isfinite(replayed["energy"])
    _require(torch.equal(replayed["physical"], active & physical), "Wrong replay alarm")
    _require(torch.equal(replayed["invalid"], active & ~torch.isfinite(replayed["cost"])),
             "Wrong replay invalid marker")


def audit(c, raw):
    results = control.audit(c, raw)
    old, rep = _part(raw, "original_"), _part(raw, "replay_")
    _require(torch.equal(raw["remaining"], c["clock"]-torch.arange(c["horizon"])), "Wrong terminal clock")
    _require(torch.equal(raw["executed"], raw["action"]), "Closed-loop action mismatch")
    _require(torch.equal(raw["bad"], raw["estimate_bad"] | raw["solve_bad"] | ~torch.isfinite(raw["cost"])),
             "Missing closed-loop numerical failure")
    _require(torch.equal(raw["latent"], raw["estimate_bad"] | (raw["monitor_max"] > 100.)),
             "Wrong closed-loop latent alarm")
    _require(torch.equal(raw["solve_bad"], raw["bad_iter"] >= 0), "Missing solver failure")
    _require(not raw["action"][raw["solve_bad"]].any(), "Missing zero fallback")
    _require(torch.allclose(raw["initial"], old["initial"], atol=2.e-12, rtol=2.e-12),
             "Changed paired initial energy")
    torch.testing.assert_close(raw["y"][0], old["y"][0], rtol=3.e-6, atol=3.e-6)
    audit_replay(old, rep, raw["initial"])
    torch.testing.assert_close(rep["y"][0][rep["active"][0]], raw["y"][0][rep["active"][0]],
                               atol=3.e-6, rtol=3.e-6)
    return results

def paired(raw):
    """Compact by-start arrays, preserving failed denominators and both event clocks."""
    from pde_wm.wave10_risk_summary import endpoints, first

    old, rep = _part(raw, "original_"), _part(raw, "replay_")
    def endpoints_of(r):
        return endpoints(*(r[k].numpy() for k in ("cost", "zero", "action", "physical",
                                                  "latent", "bad", "reference")))

    new, original = endpoints_of(raw), endpoints_of(old)
    both = original["valid"] & new["valid"]
    out = dict(new)
    out.update({"original_"+k: v for k, v in original.items()})
    flip = ((original["gain"] < 0) & (new["gain"] > 0)) | ((original["gain"] > 0) & (new["gain"] < 0))
    out.update(both_valid=both, recovered=new["valid"] & ~original["valid"],
               newly_invalid=~new["valid"] & original["valid"],
               both_invalid=~new["valid"] & ~original["valid"],
               sign_flip=both & flip,
               replay_steps=rep["active"].sum(0).numpy(), strict_steps=rep["strict"].sum(0).numpy())
    action_delta = (raw["action"]-old["action"]).abs().amax(-1)
    out["initial_action_error"] = action_delta[0].numpy()
    # Discrepancy clocks describe numerical separation. They never change an alarm or stop.
    for key, err, limit in (
            ("replay_energy", rep["energy_error"], 1.e-9+2.e-10*old["energy"].abs()),
            ("replay_sensor", rep["y_error"], 3.e-6+3.e-6*old["y"].abs().amax(-1)),
            ("feedback_action", action_delta, 3.e-6)):
        out["first_"+key+"_difference"] = first((rep["active"] & torch.isfinite(err) & (err > limit)).numpy())
    for tag, r in (("", raw), ("original_", old)):
        for name, flag in (("paid", ~torch.isfinite(r["cost"])), ("solve", r["solve_bad"]),
                           ("observation", ~torch.isfinite(r["y"]).all(-1))):
            out[tag+"first_"+name] = first(flag.numpy())
    for name in ("physical", "invalid"):
        out["first_replay_"+name] = first(rep[name].numpy())
        out["first_strict_"+name] = first((rep["strict"] & rep[name]).numpy())
    for event, clock in (("physical", original["first_physical"]), ("paid", out["original_first_paid"])):
        def at(x):
            return np.take_along_axis(x.numpy(), np.maximum(clock[None]-1, 0), 0)[0]
        valid = (clock > 0) & at(rep["active"])
        key = "replay_at_"+event+"_"
        out[key+"present"] = valid
        out[key+"invalid"] = valid & at(rep["invalid"])
        out[key+"alarm"] = valid & at(rep["physical"])
        for k in ("energy", "cost", "high", "transport", "energy_error", "y_error"):
            out[key+k] = np.where(valid, at(rep[k]), np.nan)
    return out


def describe(data):
    """One solver setting, one fit or all three fits stacked on axis zero."""
    out = {}
    for j, name in enumerate(ARMS):
        def count(key):
            return int(data[key][..., -1, j, :].sum())
        def events(key):
            return int((data[key][..., j, :] > 0).sum())
        def gain(key):
            values = data[key][..., -1, j, :]
            return float(values.mean()) if np.isfinite(values).all() else None

        row = dict(starts=data["valid"][..., -1, j, :].size,
                   mean_gain=gain("gain"), original_mean_gain=gain("original_gain"),
                   first_action_error_max=float(data["initial_action_error"][..., j, :].max()),
                   replay_steps=int(data["replay_steps"][..., j, :].sum()),
                   strict_steps=int(data["strict_steps"][..., j, :].sum()))
        for key in ("negative", "alarm", "physical_alarm", "latent_alarm", "adverse", "invalid_numerator",
                    "invalid_reference", "valid", "original_valid", "original_negative", "original_alarm",
                    "original_physical_alarm", "original_invalid_numerator", "original_invalid_reference",
                    "both_valid", "recovered", "newly_invalid", "both_invalid", "sign_flip"):
            row[key] = count(key)
        for key in ("first_paid", "original_first_paid", "first_replay_invalid", "first_replay_physical",
                    "first_replay_energy_difference", "first_replay_sensor_difference",
                    "first_feedback_action_difference",
                    "first_strict_invalid", "first_strict_physical", "replay_at_paid_present",
                    "replay_at_paid_invalid", "replay_at_paid_alarm", "replay_at_physical_present",
                    "replay_at_physical_invalid", "replay_at_physical_alarm"):
            row[key] = events(key)
        out[name] = row
    return out


@torch.no_grad()
def execute(c, device="cuda"):
    """Replay then restart feedback. Never resimulate the archived nominal solver."""
    _require(c in config("rictrial")+config("riccheck"), "Unregistered configuration")
    tick = time.monotonic()
    src, old, meta, receipt = released(c)
    p = Refined(c, src, old, meta, device)
    timings = control.Timings(device)
    prepared = time.monotonic()
    replayed = replay(p, old, timings)
    audit_replay(old, replayed, p.initial.cpu())
    start = time.monotonic()
    raw, diagnostics = feedback(p, c, timings)
    raw["elapsed"] = timings.report()
    raw.update({"original_"+k: v for k, v in old.items() if k != "elapsed"})
    raw.update({"replay_"+k: v for k, v in replayed.items()})
    loop = time.monotonic()-start
    results = audit(c, raw)
    replay_count = int(replayed["active"].sum())
    closed_count = (1+len(ARMS))*c["n"]*c["horizon"]
    info = dict(**p.info, arms=list(ARMS), optimizer=diagnostics, archive=receipt,
                load_seconds=prepared-tick, replay_seconds=start-prepared, loop_seconds=loop,
                replay_steps=replay_count, feedback_steps=closed_count, period_steps=replay_count+closed_count,
                rk4_steps=(replay_count+closed_count)*p.spec["substeps"],
                results=results, paired=describe(paired(raw)))
    return raw, info


def collect(folder, revision):
    """Return start arrays and JSON metadata for a fully released refinement group."""
    from pde_wm.wave10_risk_summary import combine, ENDS

    expected = config(folder.name)
    jobs = entries(folder, revision)
    _require([c for c, _, _ in jobs] == expected, "Refinement roster mismatch")
    summaries, blocks, receipts = {}, [], []
    for scheme in GRIDS:
        parts = []
        for c, path, chain in jobs:
            if c["scheme"] != scheme:
                continue
            m, raw = read(path/"summary.json"), records(path)
            _require(m["solver"] == settings(scheme) and m["arms"] == list(ARMS), "Changed solver or order")
            _require(m["archive"]["commands"] == tensor_id(raw["original_action"]) and
                     m["archive"]["attempts"][-1]["records"] == c["source_records"],
                     "Different original commands")
            audit(c, raw)
            part = paired(raw)
            _require(describe(part) == m["paired"], "Changed paired summary")
            parts.append(part)
            receipts.append(dict(job=path.parent.name, config=c, attempts=chain, inputs=m["source"]["input_id"],
                                 weights=m["weights"], archive=m["archive"], rk4_steps=m["rk4_steps"]))
        blocks.append(combine(parts))
        summaries[scheme] = describe(blocks[-1])
    combined = combine(blocks)
    _require(all(np.array_equal(v, np.broadcast_to(v[0], v.shape), equal_nan=True)
                 for k, v in combined.items() if k.startswith("original_")),
             "Nominal comparison changed between grids")
    return combined, dict(schemes=list(GRIDS), fits=sorted({c["fit"] for c in expected}), arms=list(ARMS),
                          ends=[x for x in ENDS if x <= expected[0]["horizon"]], jobs=receipts, paired=summaries)
