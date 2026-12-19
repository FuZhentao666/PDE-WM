"""Single-period physics interventions at fixed states from the veto experiment.

Keep both incoming histories, the proposed (before veto) actuator and the drive.
The replay uses *executed* actions. No observation or policy is synthesized again.
"""
from __future__ import annotations

import numpy as np
import torch

from pde_wm import wave10_galerkin as spectral
from pde_wm import wave10_veto as veto
from pde_wm.wave10_galerkin import require

POLICIES = ("contrast_veto", "oracle_veto")
ARM = tuple(veto.ARMS.index(name) for name in POLICIES)
TIMES = ("first", "50")
WORLDS = ("none", "F", "V", "VF", "A", "AF", "AV", "AVF")
CASES = tuple((law, clock) for clock in ("native", "half", "exact")
              for law in WORLDS if clock != "exact" or "A" not in law)
# For each snapshot the fields are (untreated, controlled, drive, unfettered actuator).
# Reference energies are the two incoming fields followed by U, X and P.
BASE = CASES.index(("AVF", "native"))
TOL = 2.e-11
FIXED = 50


def targets(checks, fixed=FIXED):
    """Return the two unmodified calendar indices, one-based with -1 for absent."""
    orders = [checks[p]["order"] for p in POLICIES]
    valid = np.array([o["valid"] for o in orders])
    first = np.array([o["first"] for o in orders])
    require(valid.ndim == 2 and valid.dtype == np.bool_ and first.shape == valid.shape
            and first.dtype.kind == "i" and np.all((first == -1) | (valid & (first >= 2)))
            and 1 <= fixed <= veto.H and np.all(first <= veto.H), "Invalid witness selection")
    return np.stack((first, np.where(valid, fixed, -1)), axis=1).astype(np.int64)


def references(trace, dates):
    """Read costs from the original branches, without using replayed states."""
    n, h = trace["trial"].shape[1:3]
    require(dates.shape == (len(ARM), 2, n) and (dates <= h).all(), "Date beyond path")
    idx = np.argwhere(dates > 0)
    arm, timing, start = idx.T
    j = dates[arm, timing, start] - 1
    k = np.asarray(ARM)[arm]
    e = trace["energy"].numpy()
    trial = trace["trial"].numpy()
    take = trace["selected"].numpy()
    executed = np.where(take, e[1:21:2], e[2:21:2])
    actual = np.concatenate((e[:1], executed[list(ARM)]))
    z = np.concatenate((trace["initial"].numpy()[:, None], e[0]), axis=1)
    x = np.concatenate((np.broadcast_to(z[:, :1], (len(veto.ARMS), n, 1)), executed), axis=2)
    u = trial[k, start, j].astype(np.float64)
    fee = .01*np.square(u).mean(axis=-1)
    ref = np.stack((z[start, j], x[k, start, j], z[start, j+1],
                    e[2*k+2, start, j], e[2*k+1, start, j]+fee), axis=-1)
    return (dict(index=idx, period=j+1, reference=ref, accepted=take[k, start, j],
                 proposal=u, fee=fee), actual)


def compact(flow, fields):
    """Pack only retained Fourier modes, including the implicit real-field symmetry."""
    k = flow.k
    require(fields.shape[-2:] == (flow.n, flow.n//2+1), "Incorrect Fourier grid")
    return torch.cat((fields[..., :k+1, :k+1], fields[..., -k:, :k+1]), -2)


def gate(costs):
    """The three last-axis entries are untreated, local zero and proposal with fee."""
    u, x, p = np.moveaxis(costs, -1, 0)
    finite = np.isfinite(costs).all(axis=-1)
    return finite & (x-p > 1.e-9*np.maximum(1., np.maximum(p, x)))


def distances(observed, target):
    """Return the absolute error and the error in units of the declared tolerance."""
    error = np.abs(observed-target)
    return np.where(np.isfinite(error), error, np.inf), error / (TOL*(1.+np.abs(target)))


def prefix_errors(record, seen, actual):
    """Compare every step on each required incoming history, up to each snapshot."""
    arm, _, start = record["index"].T
    n = len(start)
    if seen.shape[-1] == 0:
        return np.zeros((n, 3), dtype=np.float64)
    ref = actual[..., :seen.shape[-1]]
    require(seen.shape == ref.shape, "Changed replay axes")
    with np.errstate(invalid="ignore", over="ignore"):
        error, scaled = distances(seen, ref)
        stats = np.stack((np.maximum.accumulate(error, axis=-1),
                          np.maximum.accumulate(np.where(np.isfinite(scaled), scaled, np.inf), axis=-1),
                          (seen != ref).cumsum(axis=-1)), axis=-1)
    last = record["period"]-2
    match = np.stack([stats[k, start, last] for k in (np.zeros_like(arm), arm+1)])
    out = np.maximum(match[0], match[1])
    out[:, 2] = match[:, :, 2].sum(axis=0)
    out[last < 0] = 0.
    return out


@torch.no_grad()
def replay_fields(flow, bank, trace, record, steps, padded=False):
    """Reconstruct just the two controlled trajectories and their common reference.

    Preserve the original 25-branch actuator GEMM. If requested, also preserve
    the original FFT dimensions and branch positions for all selected states.
    """
    g = flow.n
    dev = flow.visc.device
    n, h = trace["trial"].shape[1:3]
    size = len(veto.ARMS)
    branches = 1+2*size+len(veto.CUTS)
    require((len(bank["initial"]), len(bank["drive"][0])) == (n, h), "Changed incoming inputs")
    drive = bank["drive"].transpose(0, 1).contiguous().to(dev)
    actuator = spectral.spatial_map(bank["jets"], g, dev)
    forcing = spectral.spatial_map(spectral.forcing_basis(), g, dev)
    trial = trace["trial"].permute(2, 0, 1, 3).contiguous().to(dev)
    selected = trace["selected"][list(ARM)].permute(2, 0, 1).to(dev)
    zero = trial.new_zeros(n, 8)
    end = int(record["period"].max(initial=0))
    grid = spectral.embed(bank["initial"], g).to(dev)
    w = grid.expand(3, *grid.shape).contiguous()
    fields = w.new_empty((len(record["index"]), 4, *grid.shape[1:]))
    pos = torch.as_tensor(record["index"], device=dev)
    base = torch.tensor(ARM, device=dev)
    dates = [torch.as_tensor(np.flatnonzero(record["period"] == j+1), device=dev)
             for j in range(end)]
    seen = []
    for j in range(end):
        # Match the layout of the original small actuator and external drive products.
        cmd = torch.stack((trial[j], torch.zeros_like(trial[j])), dim=1).flatten(0, 2)
        cmd = torch.cat([zero, cmd, zero.repeat(len(veto.CUTS), 1)]).double()
        cmd = spectral.linear_combination(cmd, actuator, g).view(branches, n, g, -1)
        ext = spectral.linear_combination(drive[j], forcing, g)
        proposals = cmd[1+2*base]
        at = dates[j]
        if at.numel():
            k, _, i = pos[at].unbind(-1)
            fields[at] = torch.stack((w[0, i], w[k+1, i], ext[i], proposals[k, i]), dim=1)
        if j+1 == end:
            break
        if padded:
            state = w.new_zeros((branches, n, *grid.shape[1:]))
            state[0] = w[0]
            state[1+2*base] = state[2+2*base] = w[1:]
            f = ext.unsqueeze(0)+cmd
        else:
            state = w
            action = torch.where(selected[j, ..., None, None], proposals, cmd[2+2*base])
            f = ext.unsqueeze(0)+torch.cat([cmd[:1], action])
        state, f = state.flatten(0, 1), f.flatten(0, 1)
        for _ in range(steps):
            state = flow.step(state, f)
        advanced = state.reshape(-1, n, g, g//2+1)
        if padded:
            yes, no = advanced[1+2*base], advanced[2+2*base]
            active = torch.where(selected[j, ..., None, None], yes, no)
            w = torch.cat((advanced[:1], active))
        else:
            w = advanced
        seen.append(flow.energy(w.flatten(0, 1))[0].reshape(3, n))
    observed = (torch.stack(seen, dim=-1).cpu().numpy() if seen else
                np.empty((3, n, 0), dtype=np.float64))
    return fields, observed


def integrate(flow, y, source, steps, law, clock):
    """One period, holding all active forcing terms fixed across RK stages."""
    require((law, clock) in CASES and steps > 0, "Unknown physics or time rule")
    if clock == "exact":
        dt = steps*flow.dt
        if "V" not in law:
            return y+dt*source
        rate = flow.visc
        scale = torch.expm1(dt*rate)/torch.where(rate == 0, -torch.ones_like(rate), rate)
        return torch.exp(dt*rate)*y+torch.where(rate == 0, dt, scale)*source
    if law == "AVF" and clock == "native":
        for _ in range(steps):
            y = flow.step(y, source)
        return y
    sub = 2 if clock == "half" else 1
    dt = flow.dt / sub

    def rhs(w):
        if "A" in law:
            a = flow.nonlinear(w)
            return (a+w*flow.visc if "V" in law else a)+source
        return w*flow.visc+source if "V" in law else source

    for _ in range(steps*sub):
        a = rhs(y)
        b = rhs(y+(dt/2)*a)
        c = rhs(y+(dt/2)*b)
        d = rhs(y+dt*c)
        y = y+(dt/6)*(a+d+2*(b+c))
    return y


@torch.no_grad()
def costs(flow, fields, fee, steps, law, clock, padded_size=None):
    """Hold a proposal fixed in each law. Only the third branch pays a fee."""
    z, x, drive, action = fields.unbind(1)
    before = torch.cat([z, x, x])
    f = drive if "F" in law else torch.zeros_like(drive)
    source = torch.cat([f, f, f+action])
    if padded_size is not None:
        require(padded_size >= len(before), "Padded batch too small")
        extra = source.new_zeros((padded_size-len(before), *source.shape[1:]))
        before, source = torch.cat((before, extra)), torch.cat((source, extra))
    after = integrate(flow, before, source, steps, law, clock)
    energy = flow.energy(after)[0][:3*len(z)].reshape(3, len(z)).T.cpu().numpy()
    energy[:, 2] += fee
    return energy


def validate(record):
    """Mark any disagreement of the true replay. Retain all mismatches."""
    incoming = record["incoming"]
    full = record["costs"][:, BASE]
    ref = record["reference"]
    accepted = gate(full)
    paid = np.where(accepted, full[:, 2], full[:, 1])
    expected_paid = np.where(record["accepted"], ref[:, 4], ref[:, 3])
    order = np.equal(paid > full[:, 0], expected_paid > ref[:, 2])
    order &= np.equal(full[:, 1] > full[:, 0], ref[:, 3] > ref[:, 2])
    order &= np.equal(incoming[:, 0] >= incoming[:, 1], ref[:, 0] >= ref[:, 1])
    first = record["index"][:, 1] == 0
    require(np.all(~first | ((ref[:, 0] >= ref[:, 1]) & (ref[:, 3] >= expected_paid)
                             & (expected_paid > ref[:, 2]))), "Incorrect first excess")
    observed = np.concatenate((incoming, full), axis=-1)
    with np.errstate(invalid="ignore", over="ignore"):
        _, scaled = distances(observed, ref)
    return (np.isfinite(ref).all(1) & np.isfinite(observed).all(1)
            & (scaled <= 1.).all(1) & (record["prefix"][:, 1] <= 1.)
            & (accepted == record["accepted"]) & order)


@torch.no_grad()
def run_once(flow, bank, trace, checks, steps, padded=False, fixed=FIXED):
    dates = targets(checks, fixed)
    record, actual = references(trace, dates)
    fields, seen = replay_fields(flow, bank, trace, record, steps, padded)
    record["prefix"] = prefix_errors(record, seen, actual)
    record["incoming"] = flow.energy(fields[:, :2])[0].cpu().numpy()
    k = len(fields)
    out = np.empty((k, len(CASES), 3), dtype=np.float64)
    if k:
        for i, (law, clock) in enumerate(CASES):
            pad = 25*len(bank["initial"]) if padded and i == BASE else None
            out[:, i] = costs(flow, fields, record["fee"], steps, law, clock, pad)
    record["costs"] = out
    record["ok"] = validate(record)
    return record, compact(flow, fields).cpu().numpy()


def evaluate(flow, bank, trace, checks, steps, fixed=FIXED):
    """Batch recovery changes no data, tolerances or intervention definitions."""
    record, box = run_once(flow, bank, trace, checks, steps, fixed=fixed)
    failed = int((~record["ok"]).sum())
    if failed:
        record, box = run_once(flow, bank, trace, checks, steps, padded=True, fixed=fixed)
    return record, box, failed
