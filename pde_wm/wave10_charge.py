"""Paired, privileged pulse selectors on fresh, frozen flow panels."""
from __future__ import annotations

import os
from pathlib import Path
import time

import torch

from pde_wm import wave10_galerkin as spectral
from pde_wm import wave10_margin as ray
from pde_wm import wave10_veto as source
from pde_wm.wave10.common import atomic, hashes, ident
from pde_wm.wave10.physical import _device
from pde_wm.wave10_galerkin import require

STUDY = Path(os.getenv("WAVE10_CHARGE_OUTPUT", "outputs/wave10_charge"))
N, H, ENDS, SCALES = ray.N, ray.H, ray.ENDS, ray.SCALES
BLOCKS = tuple((d, t, 211615303 + 509*i, 221619811 + 509*i)
               for i, (d, t) in enumerate(source.SOURCES))
ARMS = tuple(f"{sensor}_{rule}{m}" for sensor in ray.SOURCES for m in (2, 4)
             for rule in ("sum", "each"))
LENGTHS = (2, 2, 4, 4)*2
LABELS = ("zero", *ARMS)
LONG = (2, 3, 6, 7)
EACH = (1, 3, 5, 7)


def better(a):
    """Strict cost decrease from option 0, measured on a single offset or prefix."""
    return a[..., :1]-a > 1.e-9*torch.maximum(a[..., :1], a).clamp_min(1.)


def choices(terms, distance, fee, invalid, valid_offset):
    """Last axes are five command fractions, then four charge offsets.

    The two eligibility sets are evaluated on the same actual history. Inactive
    offsets have zero charges. A missing required cost invalidates even a
    rejected alternative.
    """
    first = terms[..., 0]
    tol = 1.e-9*torch.maximum(first[..., :1], first).clamp_min(1.)
    eligible = (first[..., :1]-first)-(distance+fee) > tol
    valid = torch.isfinite(terms).all(-1).all(-1) & torch.isfinite(distance+fee).all(-1) & ~invalid
    total = first
    every = torch.ones_like(eligible)
    for j in range(1, 4):
        part = terms[..., j]
        include = valid_offset[..., j, None]
        total = total+part
        valid = valid & torch.isfinite(total).all(-1)
        eligible = eligible & (better(total) | ~include)
        every = every & (better(part) | ~include)
    eligible[..., 0] = True
    every[..., 0] = True

    def minimize(mask):
        index = total.masked_fill(~mask, torch.inf).argmin(-1)
        return torch.where(valid, index, 0)
    return minimize(eligible), minimize(eligible & every), ~valid, total


def offsets(h, device):
    count = torch.tensor(LENGTHS, device=device)
    j = torch.arange(4, device=device)
    left = torch.arange(h, 0, -1, device=device)
    return (j < count[:, None, None, None]) & (j < left[:, None])


def costs(field, proposal, scales):
    fee = .01*proposal.double().square().mean(-1, keepdim=True)*scales.square()
    out = field.clone()
    out[..., 0] += fee
    return out, fee


def selected(two):
    out = two[0].clone()
    out[list(EACH)] = two[1][list(EACH)]
    return out


@torch.no_grad()
def simulate(bank, env, scheme, reader, device="cuda", verbose=True):
    spec = source.settings(env, scheme)
    g, k, steps = (spec[key] for key in ("grid", "cutoff", "substeps"))
    op = spectral.FourierFlow(g, k, spec["reynolds"], spec["dt"], device)
    sites, mapping = (bank[key].to(device) for key in ("sites", "original_readout"))
    drive, noise = (bank[key].transpose(0, 1).contiguous().to(device) for key in ("drive", "noise"))
    a, n, h, l = len(ARMS), len(bank["initial"]), len(drive), len(SCALES)
    zero = spectral.embed(bank["initial"], g).to(device)
    initial = op.energy(zero)[0].cpu()
    active = zero.expand(a, -1, -1, -1).contiguous()
    prev = torch.zeros(a, n, 8, dtype=torch.float32, device=device)
    antennas = spectral.spatial_map(bank["jets"], g, device)
    forcing = spectral.spatial_map(spectral.forcing_basis(), g, device)
    scales = torch.tensor(SCALES, dtype=torch.float64, device=device)
    included = offsets(h, device)
    jobs, baseline, loads = [], [], {}
    start = time.monotonic()
    for t in range(h):
        # Neither observer sees the future drives. The privileged comparison
        # uses only the scheduled drive at the given offset.
        for j in range(t, min(t+4, h)):
            if j not in loads:
                loads[j] = spectral.linear_combination(drive[j], forcing, g)
        f = op.physical(active.flatten(0, 1))[:, ::g//64, ::g//64].reshape(a, n, 64, 64)
        trial, latent, invalid = ray.propose(f, t, noise[t], prev, reader, sites, mapping)
        safe = torch.where(invalid[..., None], 0., trial)
        u = (safe[:, None].double()*scales[None, :, None, None]).reshape(a*l*n, 8)
        combined = loads.pop(t).repeat(1+a*l, 1, 1)
        combined[n:] += spectral.linear_combination(u, antennas, g)
        init = active[:, None].expand(a, l, n, g, g//2+1).reshape(a*l*n, g, g//2+1)
        final = ray.advance(op, torch.cat([zero, init]), combined, steps)
        zero = final[:n]
        baseline.append(op.energy(zero)[0])
        options = final[n:].reshape(a, l, n, g, -1)
        distance = op.energy(options-options[:, :1])[0].transpose(1, 2)
        field = distance.new_zeros((a, n, l, 4))
        field[..., 0] = op.energy(options)[0].transpose(1, 2)
        branch = options
        for j in range(1, min(4, h-t)):
            if j == 2:
                branch = branch[list(LONG)]
            b = len(branch)
            later = ray.advance(op, branch.flatten(0, 2), loads[t+j].repeat(b*l, 1, 1), steps)
            branch = later.reshape(b, l, n, g, -1)
            value = op.energy(branch)[0].transpose(1, 2)
            if j == 1:
                field[..., j] = value
            else:
                field[list(LONG), :, :, j] = value
        terms, fee = costs(field, safe, scales)
        index = selected(choices(terms, distance, fee, invalid, included[:, :, t]))
        indices = index[:, None, :, None, None].expand(-1, 1, -1, g, g//2+1)
        active = options.gather(1, indices).squeeze(1)
        executed = safe.double()*scales[index][..., None]
        prev = executed.float()
        jobs.append(dict(field=field, distance=distance, trial=trial, choice=index,
                         executed=executed, latent=latent, invalid=invalid))
        if verbose and (t+1) % 25 == 0:
            if device == "cuda":
                torch.cuda.synchronize()
            print("Decisions", t+1, "seconds", round(time.monotonic()-start, 2), flush=True)
    return dict(initial=initial, zero=torch.stack(baseline, 1).cpu(),
                **{k: torch.stack([v[k] for v in jobs], 2).cpu() for k in jobs[0]})


def audit(trace, ends=ENDS):
    """Check every trial and decision. Retain every prefix, including invalid paths."""
    from pde_wm.wave10.telemetry import list_finite
    field, distance, trial, index, cmd, latent, invalid, zero, initial = (
        trace[k] for k in ("field", "distance", "trial", "choice", "executed", "latent",
                           "invalid", "zero", "initial"))
    a, n, h = invalid.shape
    l = len(SCALES)
    require(a == len(ARMS) and tuple(sorted(set(ends))) == tuple(ends) and 0 < min(ends)
            and max(ends) == h and initial.shape == (n,) and zero.shape == (n, h)
            and trial.shape == cmd.shape == (a, n, h, 8) and field.shape == (a, n, h, l, 4)
            and distance.shape == (a, n, h, l) and index.shape == latent.shape == invalid.shape,
            "Bad charge trace")
    require(index.dtype == torch.int64 and 0 <= index.min() and index.max() < l
            and invalid.dtype == latent.dtype == torch.bool and trial.dtype == torch.float32
            and field.dtype == distance.dtype == cmd.dtype == initial.dtype == zero.dtype == torch.float64,
            "Wrong decision representation")
    require(not (invalid & ~latent).any() and torch.isfinite(initial).all(), "Invalid initial data or alarms")
    for t in (zero, field, distance, initial):
        require((t[torch.isfinite(t)] >= 0.).all(), "Negative energy")
    base_gap = distance[..., 0][torch.isfinite(field[..., 0, 0])]
    require(base_gap.eq(0).all(), "Nonzero reference gap")
    for j in (0, 4):
        source.same(trial[j:j+4, :, 0], trial[j:j+1, :, 0].expand(4, -1, -1),
                    "Unpaired first proposals", 2.e-6)
    source.same(field[:, :, 0, 0, 0], zero[:, 0].expand(a, -1), "Unpaired zero path", 1.e-10)
    include = offsets(h, "cpu")
    require(field.masked_select(~include.unsqueeze(-2)).eq(0).all(), "Nonzero after preview deadline")
    scales = torch.tensor(SCALES, dtype=torch.float64)
    safe = torch.where(invalid[..., None], 0., trial)
    require(torch.isfinite(safe).all() and safe.abs().max() <= .300001, "Invalid proposal")
    terms, fee = costs(field, safe, scales)
    total_idx, each_idx, bad, total = choices(terms, distance, fee, invalid, include)
    require(torch.equal(index, selected((total_idx, each_idx))) and not (index[bad] != 0).any(),
            "Changed charge decision")
    source.same(cmd, safe.double()*scales[index][..., None], "Changed applied command")
    source.same(ray.chosen(fee, index), .01*cmd.square().mean(-1), "Incorrect effort", 2.e-16)
    opt = ray.chosen(total, total_idx)
    gap = ray.chosen(total, each_idx)-opt
    require((gap[~bad] >= 0).all(), "Smaller objective on restricted set")
    use = terms.gather(-2, index[..., None, None].expand(-1, -1, -1, 1, 4)).squeeze(-2)
    baseline = terms[..., 0, :]
    paid = use[..., 0]
    immediate = baseline[..., 0]-paid
    slack = immediate-ray.chosen(distance+fee, index)
    require((slack[(~bad) & index.ne(0)] > 0).all(), "Lost immediate margin")
    cost = torch.cat([zero[None], paid]).cumsum(-1)
    state = torch.cat([zero[None], ray.chosen(field[..., 0], index)])
    flags = torch.zeros(n, h, dtype=torch.bool)
    numeric = (~torch.isfinite(cost)) | torch.cat([flags[None], bad])
    physical = (~torch.isfinite(cost)) | (state > 100*initial.clamp_min(1.)[None, :, None])
    monitor = torch.cat([flags[None], latent])
    rows = {name: dict(numerical=source.first_bad(numeric[i]).tolist(),
                       physical=source.first_bad(physical[i]).tolist(),
                       latent=source.first_bad(monitor[i]).tolist(), by_horizon={})
            for i, name in enumerate(LABELS)}
    for end in ends:
        # At a prefix boundary, the actual choice can depend on later drives.
        # Score only the offsets lying inside the prefix.
        inc = offsets(end, "cpu")
        act = use[:, :, :end].masked_fill(~inc, 0.)
        ref = baseline[:, :, :end].masked_fill(~inc, 0.)
        single = ref-act
        summed = ref.cumsum(-1)-act.cumsum(-1)
        ok = inc & (~bad[:, :, :end, None])
        require((summed[ok] >= 0.).all() and (single[list(EACH)][ok[list(EACH)]] >= 0.).all(),
                "A supposedly safe trial failed its check")

        def through(v):
            return v[:, :, :end].sum(-1)

        out = dict(instant=through(immediate), preview=summed[..., -1].sum(-1),
                   individual_min=single.masked_fill(~inc, torch.inf).amin((-2, -1)),
                   prefix_min=summed.masked_fill(~inc, torch.inf).amin((-2, -1)),
                   individual_bad=(single < 0.).sum((-2, -1)),
                   prefix_bad=(summed < 0.).sum((-2, -1)),
                   slack=through(slack), fee=through(ray.chosen(fee, index)),
                   nonzero=through(cmd.abs().amax(-1).gt(0)),
                   changed=through(total_idx.ne(each_idx)), trial_gap=through(gap))
        for i, name in enumerate(LABELS):
            values = dict(cost=list_finite(cost[i, :, end-1]))
            if i:
                values.update({k: list_finite(v[i-1]) for k, v in out.items()})
            rows[name]["by_horizon"][str(end)] = values
    advances = n*h+n*l*int(include.sum())
    return dict(initial=list_finite(initial), rows=rows, trace=ident(hashes(trace)),
                periods=len(LABELS)*n*h, solver_branches=advances)


def run(out, c, proof):
    device = _device("cuda")
    readers, sources = source.controllers(c["env"], c["train_ds"], c["seed"], "cuda")
    bank, info = source.inputs(c["env"], c["ds"], c["evaluation"], n=N)
    require(proof == dict(**info, sources=sources), "Input field, forcing, fit or sensors changed")
    trace = simulate(bank, c["env"], c["scheme"], readers["contrast"])
    report = audit(trace)
    atomic(out/"trace.pt", trace)
    return dict(**report, input_id=proof["input_id"], sources={"contrast": sources["contrast"]},
                device_name=device, physics=source.settings(c["env"], c["scheme"]))
