"""Privileged one-period acceptance and exact cost accounting on independent solvers.

World state stays on the selected numerical grid. Both candidates are evaluated
from the same current field. Only the executed candidate affects later inputs.
"""
from __future__ import annotations

import os
from pathlib import Path
import time

import torch

from pde_wm import wave10_galerkin as spectral
from pde_wm.wave10 import fir, observer
from pde_wm.wave10.common import atomic, base, environment, hashes, ident, load, tensor_id
from pde_wm.wave10.physical import _device, maps
from pde_wm.wave10.replication import BLOCKS as SOURCES
from pde_wm.wave10.teaching import layout
from pde_wm.wave10_galerkin import require
from scripts.run_wave9_long_closed_loop import _sample_forcing_and_noise

STUDY = Path(os.getenv("WAVE10_VETO_OUTPUT", "outputs/wave10_veto"))
N, H = 64, 500
ENDS = (20, 50, 100, 200, 250, 500)
TASKS = ("jets", "turb")
SCHEMES = {"low": (64, 21, 1), "wide": (128, 42, 1), "fine": (128, 42, 2)}
PHYSICS = {"jets": (100., .05, 10, 36, .02), "turb": (1000., .1, 40, 16, .03)}
RULES = ("contrast", "oracle", "state", "direct", "fir")
ARMS = tuple(name+tag for name in RULES for tag in ("", "_veto"))
CUTS = tuple((k, h) for k in (1, 3) for h in (50, 250))
LABELS = ("zero", *ARMS, *(f"{ARMS[k]}_{h}" for k, h in CUTS))
BUDGET = LABELS[:5]
BLOCKS = tuple((d, t, 151081003+487*i, 161083009+487*i) for i, (d,t) in enumerate(SOURCES))


def settings(env, scheme):
    re, delta, count, sensors, sd = PHYSICS[env]
    grid, cutoff, r = SCHEMES[scheme]
    return dict(grid=grid, cutoff=cutoff, reynolds=re, period=delta, substeps=count*r,
                dt=delta/(count*r), sensors=sensors, noise_std=sd, dtype="complex128")


def inputs(env, ds, seed, n=N, horizon=H):
    re, delta, _, sensors, sd = PHYSICS[env]
    meta = dict(env=f"ns2d_{env}_switch", num_sensors=sensors, noise_std=sd,
                spatial_dim=2, spatial_shape=(64,64))
    pde = environment(meta)
    require(pde.reynolds == re and pde.dt*pde.substeps == delta and pde.kf == 4,
            "Unexpected physical parameters")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ds)
        init = pde.sample_initial_state(n, torch.device("cpu"))
    fp, eps = _sample_forcing_and_noise(pde, meta["env"], n, horizon, sd, sensors, "multi_jump",
                                         torch.device("cpu"), seed)
    bank = dict(initial=spectral.project(init[:,0].double()), drive=spectral.selectors(fp),
                jets=spectral.project(pde.ctrl_curls.double()), noise=eps, sites=layout(meta),
                original_readout=maps(pde)[0])
    input_ids = hashes({**bank, "raw_initial":init, "forcing":fp})
    proof = dict(seed=seed, inputs=input_ids, input_id=ident(input_ids),
                 starts=[tensor_id(x) for x in init], projected=[tensor_id(x) for x in bank["initial"]])
    return bank, proof


def controllers(env, dataset, seed, device):
    anchor = load(base(env,dataset)/"anchor.pt")
    require(ident(hashes(anchor["anchor"])) == anchor["id"], "Changed anchor")
    readers, evidence = {}, {}
    for name in RULES:
        if name == "oracle":
            continue
        read = fir.restore_observer if name == "fir" else observer.restore_observer
        net, spec = read(env, dataset, seed, name, "extended", "default", device)
        expected = dict(ds=dataset, env=env, seed=42 if name=="fir" else seed, objective=name,
                        coverage="extended", sensors="default", protocol=1, anchor_id=anchor["id"])
        if name != "fir":
            expected["updates"] = 800
        require(all(spec[k]==v for k,v in expected.items()) and
                spec["state_id"]==ident(hashes(net.state_dict())), "Unexpected source weights")
        evidence[name] = dict(**expected, **{k:spec[k] for k in ("state_id","stream_id","path")})
        readers[name] = observer.Causal(net)
    return readers, evidence


def squared(w):
    return w.real.square()+w.imag.square()


def inner(flow, u, v):
    return ((u.real*v.real+u.imag*v.imag)*(2*flow.weight)).sum((-2,-1), dtype=torch.float64)


def integrate(flow, w, drive, command, steps, count):
    """RK4 with work quadrature on the first count branches only.

    The stage restriction never enters the update. Energy is half mean square.
    The remainder includes the time-discretization defect and floating error.
    """
    h = flow.dt
    f = drive+command
    before = flow.energy(w[:count])[0]
    mean = torch.zeros_like(w[:count])
    square = torch.zeros_like(before)
    viscous = 2*flow.visc*flow.weight
    for _ in range(steps):
        a = flow.rhs(w, f)
        u = w+(h/2)*a
        b = flow.rhs(u, f)
        v = w+(h/2)*b
        c = flow.rhs(v, f)
        z = w+h*c
        d = flow.rhs(z, f)
        # Every RK stage is in the retained space. Its inviscid advection
        # contributes zero enstrophy in exact Galerkin arithmetic.
        w0, w1, w2, w3 = w[:count], u[:count], v[:count], z[:count]
        mean.add_(w0+w3+2*(w1+w2))
        avg = squared(w0)+squared(w3)+2*(squared(w1)+squared(w2))
        square.add_((avg*viscous).sum((-2,-1)))
        w = w+(h/6)*(a+d+2*(b+c))
    mean.mul_(h/6)
    external = inner(flow, mean, drive[:count])
    control = inner(flow, mean, command[:count])
    visc = square*(h/6)
    resid = flow.energy(w[:count])[0]-before-external-control-visc
    return w, torch.stack((external, control, visc, resid),-1)


def accept(proposed, untreated, valid):
    tol = 1.e-9*torch.maximum(proposed, untreated).clamp_min(1.)
    return valid & ((untreated-proposed)>tol)


def pair(w, x, backup):
    return torch.where(w[..., None, None], x, backup)


def propose(active, step, noise, previous, readers, sites, fmap):
    """The oracle gets only the current full field sampled on the native lattice."""
    n = noise.shape[0]
    y = active[...,sites[:,0],sites[:,1]].float()+noise.unsqueeze(0)
    proposals, alarms, invalid = [], [], []
    for j, label in enumerate(RULES):
        sl = slice(2*j, 2*j+2)
        if label == "oracle":
            p = active[sl].reshape(2*n,-1).float() @ fmap
            mon = p
        else:
            read = readers[label]
            obs = y[sl].reshape(2*n,-1)
            est, p = read.update(step, obs, torch.ones_like(obs), previous[sl].reshape(2*n,-1))
            mon = torch.cat([obs, est, p, read.memory[0]], -1)
        action = -.25*p.clamp(-1.2, 1.2)
        bad = ~torch.isfinite(mon).all(-1)
        # Sensor magnitudes do not count toward the latent component envelope.
        vals = mon if label=="oracle" else mon[:,obs.shape[-1]:]
        alarms.append((bad | (vals.abs()>100).any(-1)).view(2,n))
        invalid.append(bad.view(2,n))
        proposals.append(action.reshape(2,n,8))
    return torch.cat(proposals), torch.cat(alarms), torch.cat(invalid)


def first_bad(a):
    return torch.where(a.any(-1), a.int().argmax(-1)+1, -1)


@torch.no_grad()
def simulate(bank, env, scheme, readers, device="cuda", verbose=True):
    spec = settings(env, scheme)
    g, k = spec["grid"], spec["cutoff"]
    op = spectral.FourierFlow(g,k,spec["reynolds"],spec["dt"],device)
    sites, fmap = (bank[t].to(device) for t in ("sites", "original_readout"))
    drive, noise = (bank[t].transpose(0,1).contiguous().to(device) for t in ("drive","noise"))
    size, n = len(ARMS), len(bank["initial"])
    grid = spectral.embed(bank["initial"],g).to(device)
    init = op.energy(grid)[0].cpu()
    active = grid.repeat(size,1,1).reshape(size,n,g,-1)
    branches = grid.repeat(len(CUTS),1,1).reshape(len(CUTS),n,g,-1)
    zero = grid
    previous = torch.zeros(size,n,8,dtype=torch.float32,device=device)
    guarded = torch.arange(size, device=device).remainder(2).bool()[:,None]
    antennas = spectral.spatial_map(bank["jets"],g,device)
    forcing = spectral.spatial_map(spectral.forcing_basis(),g,device)
    branch_ix = torch.tensor([i for i,_ in CUTS], device=device)
    limits = torch.tensor([h for _,h in CUTS], device=device)
    total_branches = 1+2*size+len(CUTS)
    steps = []
    start = time.monotonic()
    for j in range(len(drive)):
        lattice = op.physical(active.flatten(0,1))[:,::g//64,::g//64].reshape(size,n,64,64)
        trial, latent, obs_bad = propose(lattice,j,noise[j],previous,readers,sites,fmap)
        agents = torch.stack((active,active),dim=1).flatten(0,2)
        states = torch.cat([zero,agents,branches.flatten(0,1)])
        actual = torch.stack((trial,torch.zeros_like(trial)),dim=1).flatten(0,2)
        cmd = torch.cat([trial.new_zeros(n,8), actual, trial.new_zeros(len(CUTS)*n,8)]).double()
        force = spectral.linear_combination(drive[j],forcing,g).repeat(total_branches,1,1)
        w, work = integrate(op,states,force,spectral.linear_combination(cmd,antennas,g),
                            spec["substeps"],9*n)
        energies = op.energy(w)[0].reshape(total_branches,n)
        e1, e0 = energies[1:1+2*size].reshape(size,2,n).unbind(1)
        fee = .01*trial.double().square().mean(-1)
        valid = ~obs_bad & torch.isfinite(e1+fee) & torch.isfinite(e0)
        take = ~guarded | accept(e1+fee,e0,valid)
        yes, no = w[n:(1+size*2)*n].reshape(size,2,n,g,-1).unbind(1)
        active = pair(take,yes,no)
        previous = torch.where(take[:,:,None],trial,0.)
        # Before each cut the state and cost are copied exactly. The extra
        # advances of the unused cut slots keep the FFT shape constant.
        branches = pair((j<limits)[:,None], active[branch_ix], w[-len(CUTS)*n:].reshape(len(CUTS),n,g,-1))
        zero = w[:n]
        steps.append(dict(trial=trial, action=previous, selected=take, latent=latent, invalid=obs_bad,
                          energy=energies, work=work.reshape(9,n,4), stopped=op.energy(branches)[0]))
        if verbose and (j+1)%25==0:
            torch.cuda.synchronize() if device=="cuda" else None
            print("Decisions", j+1, "seconds", round(time.monotonic()-start,2), flush=True)
    trace = {k:torch.stack([step[k] for step in steps],2).cpu() for k in steps[0]}
    return dict(initial=init, **trace)


def same(x, y, name, tol=0.):
    require(x.shape == y.shape and torch.allclose(x,y,rtol=tol,atol=tol,equal_nan=True),name)


def audit(trace, ends=ENDS, cuts=CUTS):
    """Check all decisions. Keep the entire assignment even when a branch is invalid."""
    from pde_wm.wave10.telemetry import list_finite
    u, a = trace["trial"], trace["action"]
    k,n,h,j = u.shape
    require((k,j)==(10,8) and max(ends)==h and len(cuts)==4, "Wrong veto assignment")
    energy, work, stop = (trace[key] for key in ("energy","work","stopped"))
    init = trace["initial"]
    require(energy.shape==(25,n,h) and stop.shape==(4,n,h) and work.shape==(9,n,h,4)
            and init.shape==(n,) and torch.isfinite(init).all(), "Bad field ledger")
    require(not (u[torch.isfinite(u)].abs()>.300001).any(), "Wrong action limit")
    same(u[::2,:,0],u[1::2,:,0],"The first proposals differ",2.e-6)
    yes,no = energy[1:21].reshape(k,2,n,h).unbind(1)
    trial_fee = .01*u.double().square().mean(-1)
    valid = ~trace["invalid"] & torch.isfinite(yes+trial_fee) & torch.isfinite(no)
    take = trace["selected"]
    require(take[::2].all() and torch.equal(take[1::2],
            accept(yes+trial_fee,no,valid)[1::2]), "Wrong veto decision")
    same(a,torch.where(take[...,None],u,0.),"Wrong executed action after veto")
    fee = .01*a.double().square().mean(-1)
    same(fee,torch.where(take,trial_fee,0.),"Rejected action charged")
    current = torch.where(take,yes,no)
    difference = no-(current+fee)
    require(not ((difference[1::2]<0)&valid[1::2]).any(), "Veto increased the true one-period cost")
    field = torch.cat([energy[:1],current,stop])
    require(not (field[torch.isfinite(field)]<0.).any(), "Negative field energy")
    extra, extra_latent, extra_bad = [], [], []
    lat = trace["latent"]
    for i,(src,cut) in enumerate(cuts):
        require(0 < cut < h, "Invalid cut")
        same(stop[i,:,:cut],current[src,:,:cut],"Changed pre-withdrawal field",2.e-12)
        same(stop[i,:,cut:],energy[21+i,:,cut:],"Changed withdrawal continuation",2.e-12)
        on = torch.arange(h)[None,:] < cut
        extra.append(torch.where(on,fee[src],0.))
        extra_latent.append(on & lat[src])
        extra_bad.append(on & ~valid[src])
    full_fee = torch.cat([torch.zeros_like(fee[:1]),fee,torch.stack(extra)])
    cum = (field+full_fee).cumsum(-1)
    flags0 = torch.zeros_like(valid[:1])
    numeric = ~torch.isfinite(cum) | torch.cat((flags0,~valid,torch.stack(extra_bad)))
    latent = torch.cat([flags0,lat,torch.stack(extra_latent)])
    physical = ~torch.isfinite(cum) | (field>100*init.clamp_min(1.)[None,:,None])
    losses = (difference<0) | ~valid
    terms = torch.cat([work[:1],torch.where(take[:4,...,None],work[1:9:2],work[2:9:2])])
    start = torch.cat([init[None,:,None].expand(5,n,1),field[:5,:,:-1]],2)
    ok = torch.isfinite(field[:5]) & torch.isfinite(start)
    same(terms.sum(-1)[ok],(field[:5]-start)[ok],"Wrong enstrophy balance",5.e-10)
    results = {}
    for idx, label in enumerate(LABELS):
        active = 1<=idx<=k
        q = idx-1
        row = dict(physical=first_bad(physical[idx]).tolist(),numerical=first_bad(numeric[idx]).tolist(),
                   latent=first_bad(latent[idx]).tolist(), by_horizon={})
        if active:
            row.update(first_worse=first_bad(losses[q]).tolist(),
                       first_trial_invalid=first_bad(~valid[q]).tolist(),
                       command=tensor_id(a[q]),proposal=tensor_id(u[q]))
        for end in ends:
            r = dict(cost=list_finite(cum[idx,:,end-1]),fee=list_finite(full_fee[idx,:,:end].sum(-1)))
            if active:
                r.update(immediate=list_finite(difference[q,:,:end].sum(-1)),
                         accepted=take[q,:,:end].sum(-1).tolist())
            row["by_horizon"][str(end)] = r
        if idx < 5:
            weights = torch.arange(h,0,-1,dtype=torch.double)
            contributions = (terms[idx]*weights[None,:,None]).sum(1)
            turn = (terms[idx,:,:,3].abs()*weights).sum(1)
            finite = torch.isfinite(cum[idx,:,-1])
            same((contributions.sum(1)+h*init+full_fee[idx].sum(-1))[finite],
                 cum[idx,:,-1][finite], "Work accounting error",2.e-9)
            row["work"] = {key:list_finite(v) for key,v in zip(
                ("external","control","viscous","residual","absolute_residual"),
                (*contributions.unbind(1),turn))}
        results[label] = row
    return dict(initial=list_finite(init),rows=results,
                trace=ident(hashes(trace)),periods=len(LABELS)*n*h,solver_branches=25*n*h)


def run(out,c,proof):
    device = _device("cuda")
    readers, sources = controllers(c["env"],c["train_ds"],c["seed"],"cuda")
    bank, info = inputs(c["env"],c["ds"],c["evaluation"])
    require(proof==dict(**info,sources=sources), "Input certificate or fitted source changed")
    data = simulate(bank,c["env"],c["scheme"],readers)
    payload = audit(data)
    atomic(out/"trace.pt",data)
    return dict(**payload,input_id=proof["input_id"],sources=sources,device_name=device,
                physics=settings(c["env"],c["scheme"]))
