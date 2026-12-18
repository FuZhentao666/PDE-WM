"""Finite-horizon phase calculation for the exact frozen filter in a pure-load experiment.

This diagnostic uses only the two fixed development checkpoints. It reconstructs
each of the six distinct linear readouts (including masked warmup), propagates
exact renewal second moments and bounds the effect of the action constraints.
There are no state dynamics or test outcomes in the calculation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pde_wm import wave10_phase as ph
from pde_wm.wave10.common import hashes, ident
from pde_wm.wave10.load_filter import LoadFilter, TAPS
from scripts.verify_wave10_phase_law import DEFAULT, GAMMA_AT_JUMP, HORIZONS, OMEGA, geometry, renewals


def load_weights(data, env):
    with np.load(data/f"{env}_frozen.npz", allow_pickle=False) as src:
        arrays = {k:torch.from_numpy(src[k]) for k in src.files}
    if ident(hashes(arrays)) != ph.FROZEN_IDS[env]:
        raise ValueError("Frozen filter does not match the predeclared ID")
    model = LoadFilter(ph.metadata(env)["num_sensors"],8)
    model.load_state_dict(arrays,strict=True)
    return model.double().eval()


def kernel(model, count):
    """Drive every unit impulse through the actual masked observer, oldest first."""
    if not 1 <= count <= TAPS:
        raise ValueError("Window length out of range")
    s = model.sensors
    dim = count*s
    dy = torch.eye(dim,dtype=torch.double).view(dim,count,s)
    obs = torch.cat((dy.new_zeros(dim,1,s),dy.cumsum(1)),1)
    prev = obs.new_zeros(dim,count+1,model.actions)
    result = model(obs,None,torch.ones_like(obs),None,prev)[1][:,-1]
    if not result.isfinite().all():
        raise ValueError("Invalid linear response")
    return result.view(count,s,model.actions)


def noise_map(kernel, sigma):
    """Matrix from independent standard normal frame errors to a readout."""
    padding = torch.zeros_like(kernel[:1])
    return sigma*(torch.cat((padding,kernel))-torch.cat((kernel,padding))).flatten(0,1)


def correlations(h):
    """Exact E[theta_(t-i) theta_(t-j)^T]/v for all valid age pairs.

    t is a decision with t>=1. Both lags are in 0..min(t,TAPS). A window
    spans at most six transitions while consecutive renewals are >=9 apart.
    Nonexistent lags are marked as NaN.
    """
    if TAPS > 9:
        raise ValueError("Multiple renewals require a different recursion")
    p = torch.from_numpy(renewals(h)).cumsum(0)
    t = torch.arange(1,h)[:,None]
    indices = t - torch.arange(TAPS+1)[None]
    latest = p[indices.clamp_min(0)]
    prob = (latest[:,:,None]-latest[:,None,:]).abs()
    if float(prob.max()) > 1.+1.e-12:
        raise ValueError("Invalid renewal probability")
    valid = indices >= 0
    return (1.+(GAMMA_AT_JUMP-1.)*prob).masked_fill(~(valid[:,:,None]&valid[:,None,:]),torch.nan)


def magnitude(signal):
    """Universal coordinate bound using the single possible split in the window."""
    cumulative = signal.cumsum(0)
    total = cumulative[-1]
    return 1.3*(cumulative.abs()+(total-cumulative).abs()).sum(1).amax(0)


def exceptional(signal, noise, proj, hess, full):
    """Upper bounds for log10 Pr(constraint active) and log10 proxy discrepancy.

    The input has a bounded part and a Gaussian part. A union bound suffices
    for the raw and projected coordinates. Use log probabilities throughout.
    """
    b = magnitude(torch.cat((signal,signal@proj),-1))
    std = torch.cat((noise,noise@proj),-1).norm(dim=0)
    if not (std > 0).all():
        raise ValueError("Degenerate noise direction")
    z = max(0.,float(((1.2-b)/std).min()))
    log_p = min(0.,math.log(2.*len(std))-.5*z*z)
    op = math.sqrt(float(torch.linalg.eigvalsh(hess).max()))
    n = len(hess)
    linear_l4 = op*float((b[n:]+3.**.25*std[n:]).norm())
    clipped = 1.2*math.sqrt(n)*op
    # ||theta||_2 = sqrt(2)*A and ||theta M||_H <= ||theta||_2 ||M||_2 sqrt(||H||_2).
    load = 1.3*math.sqrt(2.)*float(torch.linalg.matrix_norm(full,ord=2))*op
    l4_sum = linear_l4+clipped
    coeff = 2.*(linear_l4+load)*l4_sum+l4_sum**2
    return dict(z=z, signal_max=float(b.max()), noise_sd_max=float(std.max()),
                log10_p=log_p/math.log(10.), log10_proxy=(math.log(coeff)+.25*log_p)/math.log(10.))


def harmonic_parts(signal, noise, corr, jet, hess, full):
    """Cost, cross coefficients and noise cost from averaged age moments."""
    # signal[r-1] maps measured forcing at lag r. Correlation order starts
    # with the current phase, followed by lags 1,...,count.
    transformed = signal @ hess
    energy = ph.VAR*float(torch.einsum("rib,sib,rs->",transformed,signal,corr[1:,1:]))
    noise_cost = float((noise@hess*noise).sum())
    cross = torch.einsum("rib,r->ib",transformed,corr[0,1:])
    cos, sin = [2.*ph.VAR*float((cross*(ph.measured_components(g)@full)).sum()) for g in (jet,jet+4)]
    return np.array([energy+noise_cost,cos,sin,noise_cost])


def summarize(terms):
    k,c,s,n = map(float,terms)
    radius = math.hypot(c,s)
    if not (0. < n < k) or radius <= 0.:
        raise ValueError("Invalid signal and noise moments")
    out = dict(k=k,cos=c,sin=s,noise_cost=n,noise_share=n/k,peak=radius-k,
               center=math.atan2(s,c)/OMEGA)
    if radius > k:
        width = math.acos(k/radius)/OMEGA
        out.update(negative_root=out["center"]-width,positive_root=out["center"]+width)
    else:
        out.update(negative_root=None,positive_root=None)
    return out


def evaluate(env, jet, model, data=DEFAULT):
    ops = geometry(data,env,jet)
    if not torch.equal(model.response,ops["original"].double()):
        raise ValueError("Wrong nominal response")
    meta = ph.metadata(env)
    z = ops["design"]
    full, hess, proj = [ops[k].double() for k in ("full","H","forcing_span")]
    kernels, bounds, rows, reports = {}, [], [], []
    for l in range(1,TAPS+1):
        weights = kernel(model,l)
        signal = (z.T @ weights).flip(0)
        noise = noise_map(weights,meta["noise_std"])
        kernels[l] = signal@proj, noise@proj
        bounds.append(dict(environment=env,jet=jet,history=l,**exceptional(signal,noise,proj,hess,full)))
    for h in HORIZONS:
        table = correlations(h)
        terms = np.zeros(4)
        for l,(signal,noise) in kernels.items():
            moments = table[l-1:(l if l<TAPS else h-1),:l+1,:l+1]
            if not moments.isfinite().all():
                raise ValueError("Inconsistent startup")
            terms += len(moments)/h*harmonic_parts(signal,noise,moments.mean(0),jet,hess,full)
        result = summarize(terms)
        reports.append(dict(environment=env,jet=jet,horizon=h,**result))
        for g in range(21):
            a = OMEGA*(g-jet)
            y = -terms[0]+terms[1]*math.cos(a)+terms[2]*math.sin(a)
            rows.append(dict(environment=env,jet=jet,horizon=h,array=g,displacement=g-jet,
                             saving=y,normalized=y/terms[0]))
    return rows,bounds,reports


def verify(out, data=DEFAULT):
    torch.set_num_threads(1)
    rows, bounds, reports = [], [], []
    for env in sorted(ph.TASKS):
        model = load_weights(data,env)
        for jet in ph.ACTUATORS:
            a,b,c = evaluate(env,jet,model,data)
            rows.extend(a)
            bounds.extend(b)
            reports.extend(c)
    out.mkdir(exist_ok=True,parents=True)
    with (out/"frozen.csv").open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = dict(target="pure increment nominal_saving",constraint="box plus radial",
                   weights=ph.FROZEN_IDS,cases=reports,uniform_bounds=bounds)
    (out/"frozen.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DEFAULT)
    parser.add_argument("--out",type=Path,default=DEFAULT)
    args = parser.parse_args()
    table = verify(args.out,args.data)
    for case in table["cases"]:
        if case["horizon"] == 500:
            print(case)
    for env in ph.TASKS:
        print(max((b for b in table["uniform_bounds"] if b["environment"]==env),key=lambda b:b["log10_proxy"]))
