"""Oracle-only, equal-time interventions on the original development streams.

Keep the generator, controller matrices and physical scoring times identical.
Change viscosity, initial amplitude and the opportunity to update an action.
There is no training axis. Every setting has its own untreated trajectory.
"""
from __future__ import annotations

import itertools
import time

import torch

from .bank import case, energy, effort, finite, step
from .common import atomic, environment, ident, tensor_id
from .forcing import coefficients, feedback, geometry
from .physical import _device, maps
from .telemetry import event_codes, list_finite, signed_first, summarize


DATASETS = (42, 202709)
REYNOLDS = (100, 1000)
INITIAL = (.5, 1.)
HOLDS = (2, 1)
ARMS = ("zero", "full", "span", "norm", "load")
BANDS = ("load4", "side11", "other_invariant", "other_low", "other_high")
MACRO = 250
TICK = .05
STEPS = 20


def recipes(phase, envs, datasets, seeds):
    from .recipes import job
    if (phase != "transport" or tuple(envs) != ("turb",) or not datasets
            or len(set(datasets)) != len(datasets) or not set(datasets).issubset(DATASETS)):
        raise ValueError("This intervention uses the two Turb development populations only")
    # No trial is repeated for a training label.
    for ds, re, scale, hold in itertools.product(datasets, REYNOLDS, INITIAL, HOLDS):
        yield job("transport", "Change viscosity, initial strength and feedback frequency under matched loads.",
                  env="turb", ds=ds, n=64, schedule="multi_jump", horizon=MACRO,
                  reynolds=re, initial_scale=scale, hold=hold, device="cuda", protocol=1)


def frequency_table(size, reynolds):
    """Parseval weights for the full FFT. T translates by (N/4, -N/4)."""
    if size != 64 or reynolds <= 0:
        raise ValueError("Only the registered planar mesh is supported")
    k = torch.fft.fftfreq(size, 1./size, dtype=torch.double).round().long()
    ky, kx = torch.meshgrid(k, k, indexing="ij")
    r2 = kx.square() + ky.square()
    invariant = (ky-kx).remainder(4) == 0
    load = r2 == 16
    side = (ky == kx) & (r2 == 2)
    masks = (load, side, invariant & ~load & ~side, ~invariant & (r2 < 16), ~invariant & (r2 >= 16))
    if not (torch.stack(masks).sum(0) == 1).all():
        raise ValueError("Spectral partition is not exhaustive and disjoint")
    # The final column gives positive viscous enstrophy loss rate at an instant.
    return torch.stack([*(.5 * m.double() for m in masks), r2.double()/reynolds], -1).reshape(size*size, -1)


def bands(u, table):
    f = torch.fft.fft2(u[:, 0], norm="forward")
    power = f.real.double().square() + f.imag.double().square()
    return power.flatten(1) @ table


def propose(x, f, q, operators):
    """Five policies on separate states. x is arm-major and f is a single shared batch."""
    n = len(f)
    z = x.new_zeros(n, 8)
    full, span, matched = (x[n:4*n].flatten(1) @ q).split(n, 0)
    actuate = -.25 * full.clamp(-1.2, 1.2)
    mapped = -.25 * feedback(span, "forcing_span", operators)
    scaled = -.25 * feedback(matched, "matched_norm", operators)
    load = -feedback(coefficients(f) @ operators["map"], "forcing_span", operators)
    alternatives = torch.cat([-.25 * feedback(full, law, operators)
                              for law in ("forcing_span", "matched_norm")])
    return torch.cat([z, actuate, mapped, scaled, load]), alternatives


def _diagnostics(t, arm):
    """Return complete per-path integrals, retaining any missing value."""
    def integral(key):
        return list_finite(TICK * t[key].sum(1))
    out = {k: integral(k) for k in ("tick_saving", "macro_saving", "viscous_rate", "invariant_action_sq",
                                     "residual_action_sq")}
    for j, name in enumerate(BANDS):
        for key in ("band", "tick_change", "macro_change"):
            out[key+"_"+name] = list_finite(TICK * t[key][:, :, j].sum(1))
    for name in ("tick", "macro"):
        out["first_"+name+"_branch_bad"] = signed_first(t[name+"_bad"]).tolist()
    if arm == "full":
        for k in ("span", "norm"):
            out["at_full_"+k] = integral("at_full_"+k)
            out["first_at_full_"+k+"_bad"] = signed_first(t["at_full_"+k+"_bad"]).tolist()
    return out


@torch.no_grad()
def simulate(pde, x0, fp, reynolds, hold, device="cpu"):
    """Score every .05. Branches never affect any of the five policy states.

    For each policy, compare to a zero pulse lasting one tick or a whole
    forcing interval, starting at that policy's state. Two extra branches
    instead modify the requested full-policy action for a single tick.
    """
    if (pde.resolution != 64 or pde.dt != .0025 or pde.substeps != 2*STEPS or pde.action_dim != 8
            or tuple(x0.shape[1:]) != (1, 64, 64) or fp.ndim != 3 or fp.shape[-1] != 3
            or fp.shape[0] != len(x0) or fp.shape[1] < 1 or hold not in HOLDS or reynolds not in REYNOLDS):
        raise ValueError("Transport requires the registered initial field, forcing schedule and time grid")
    # Both steps use the same matrices computed at Delta=.1.
    q = maps(pde)[0]
    operators, info = geometry(pde, device)
    if info["rank"] != 2:
        raise ValueError("The actuator geometry changed")
    controller_id = ident(dict(Q=tensor_id(q), P=tensor_id(operators["forcing_span"]),
                               load=tensor_id(operators["map"]), gain=.25, load_gain=1.))
    table = frequency_table(64, reynolds).to(device)
    q = q.to(device)
    pde = pde.to(device)
    pde.substeps = STEPS
    fp = fp.to(device)
    n, k = len(x0), len(ARMS)
    u = x0.to(device).repeat(k, 1, 1, 1)
    threshold = 100.*energy(u).clamp_min(1.)
    m = k*n
    prev = u.new_zeros(m, 8)
    zero_arms = u.new_zeros(2*(m-n), 8)
    total = torch.zeros(m, dtype=torch.double, device=device)
    track = {}
    timer = time.monotonic()
    for i in range(2*fp.shape[1]):
        f = fp[:, i//2]
        if i % hold == 0:
            a, alternative = propose(u, f, q, operators)
        # Separate histories for one-tick and whole-macro zero interventions.
        # Duplicate the first branch at even ticks for invariant FFT batch shapes.
        if i % 2 == 0:
            free_macro = u[n:]
        state = torch.cat((u, u[n:], free_macro, u[n:2*n], u[n:2*n]))
        act = torch.cat((a, zero_arms, alternative))
        field = step(pde, state, act, f.repeat(3*k, 1), reynolds)
        work = energy(field).double()
        spec = bands(field[:3*m-2*n], table)
        x = field[:m]
        free_macro = field[2*m-n:3*m-2*n]
        physical = work[:m]
        fee = effort(a).double()
        cost = physical+fee
        total = total + TICK*cost
        zone = spec[:m, :-1]
        inv = (a @ operators["forcing_span"]).double()
        row = dict(field=TICK*physical, effort=TICK*fee, cost=TICK*cost, cumulative=total,
                   action=a, action_norm=a.norm(dim=1), action_change=(a-prev).norm(dim=1),
                   saturation=torch.where(finite(a), (a.abs() >= 1.2-1.e-5).float().mean(1), torch.nan),
                   physical_flag=~finite(x) | ~total.isfinite() | (physical > threshold),
                   module=event_codes(None, None, None, a, x, total),
                   band=zone, viscous_rate=spec[:m, -1],
                   invariant_action_sq=inv.square().mean(1),
                   residual_action_sq=(a.double()-inv).square().mean(1))
        for tag, j in (("tick", m), ("macro", 2*m-n)):
            ref = torch.cat((work[:n], work[j:j+m-n]))
            ref_zone = torch.cat((zone[:n], spec[j:j+m-n, :-1]))
            row[tag+"_saving"] = ref-cost
            row[tag+"_change"] = ref_zone-zone
            row[tag+"_bad"] = ~ref.isfinite()
        for name, j in (("span", 0), ("norm", 1)):
            ref = work[3*m-2*n+j*n:3*m-n+j*n] + effort(alternative[j*n:(j+1)*n]).double()
            row["at_full_"+name] = cost[n:2*n]-ref
            row["at_full_"+name+"_bad"] = ~ref.isfinite()
        for label, value in row.items():
            track.setdefault(label, []).append(value)
        u, prev = x, a
        if i % 50 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            print("transport", reynolds, hold, i, 2*fp.shape[1], time.monotonic()-timer, flush=True)
    pde.substeps = 2*STEPS
    return {name:torch.stack(vals, 1).cpu() for name, vals in track.items()}, controller_id


def summarize_paths(tracks, bank, n, pair_id):
    ref = tracks["field"][:n]
    actual = dict(bank, zero=ref, n=n, horizon=ref.shape[1], period=TICK, dt=.0025, substeps=STEPS,
                  pair_id=pair_id, offset=0)
    rows = {}
    for j,name in enumerate(ARMS):
        t = {k:(v if k.startswith("at_full_") else v[j*n:(j+1)*n]) for k,v in tracks.items()}
        metrics = summarize(t, actual)
        metrics.update(action_sha256=tensor_id(t["action"]), integrals=_diagnostics(t, name))
        rows[name] = metrics
    return rows


def run(out, *, env, ds, n, schedule, horizon, reynolds, initial_scale, hold, device="cuda", protocol=1):
    if (env != "turb" or ds not in DATASETS or n != 64 or schedule != "multi_jump" or horizon != MACRO
            or initial_scale not in INITIAL or hold not in HOLDS or reynolds not in REYNOLDS
            or protocol != 1 or device != "cuda"):
        raise ValueError("Unregistered development intervention")
    name = _device(device)
    bank = case(env, ds, schedule, "dev", n=n, horizon=horizon)
    pde = environment(bank["meta"])
    fp = bank["forcing"][:, :horizon].contiguous()
    unscaled = bank["initial"]
    initial = initial_scale*unscaled
    if not torch.allclose(initial.flatten(1).std(1), initial.new_full((n,), 3.*initial_scale), atol=1.e-5):
        raise ValueError("Unexpected initial vorticity scale")
    tracks, controller = simulate(pde, initial, fp, reynolds, hold, device)
    # The zero and open-loop privileged load arms are frequency-invariant controls.
    zero_id = tensor_id(tracks["field"][:n])
    geometry_id = ident(dict(controller=controller, tick=TICK, dt=.0025, n=n, duration=2*horizon*TICK))
    base_id = ident(dict(input=bank["input_id"], start=tensor_id(unscaled), forcing=tensor_id(fp),
                        geometry=geometry_id))
    pair_id = ident(dict(base=base_id, re=reynolds, initial=tensor_id(initial), zero=zero_id, hold=hold))
    rows = summarize_paths(tracks, bank, n, pair_id)
    atomic(out/"transport.pt", dict(trace=tracks, labels=list(ARMS), pair_id=pair_id))
    return dict(rows=rows, input_id=bank["input_id"], evaluation_seed=bank["eval_seed"], base_id=base_id,
                controller_id=controller, geometry_id=geometry_id, initial_id=tensor_id(initial),
                unscaled_id=tensor_id(unscaled), forcing_id=tensor_id(fp), zero_id=zero_id,
                pair_id=pair_id, device_name=name, duration=2*horizon*TICK,
                score_period=TICK, updates=2*horizon//hold, max_bytes=torch.cuda.max_memory_allocated())
