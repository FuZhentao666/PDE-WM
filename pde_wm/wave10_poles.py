"""Development-only intervention on action subtraction in a six-innovation load predictor.

Commands are row vectors. Dimensions are 8 commands by m sensors, followed by
m sensors by 6 lags by 8 readouts (oldest observation difference first).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import wave10_phase as phase
from .wave10.bank import energy, effort, finite, step
from .wave10.common import atomic, hashes, ident, tensor_id
from .wave10.forcing import feedback
from .wave10.load_filter import TAPS
from .wave10.physical import _device
from .wave10.telemetry import event_codes, list_finite, signed_first, summarize
from .wave10_moments import build

RATIOS = (60, 80, 90, 95, 99, 100, 101, 105, 110, 120, 130, 160)
FILTERS = ("nominal", "supervised")


def lag_matrices(R, W, P):
    """Row-action return per tap including the derivative of both output constraints."""
    R, W, P = (np.asarray(a, dtype=np.float64) for a in (R, W, P))
    u, m = R.shape
    if W.shape[0] % m or W.shape[1] != u or P.shape != (u, u):
        raise ValueError("Incompatible actuator, readout or projection")
    return np.einsum("ij,jta,ab->tib", R, W.reshape(m, -1, u), P)


def companion(taps):
    """Actuation-only linearization with constant sensor observations, newest action first."""
    k, u, v = taps.shape
    if k < 1 or u != v:
        raise ValueError("Expected a nonempty square time series")
    M = np.zeros((k*u, k*u))
    M[:u] = np.concatenate([a.T for a in taps[::-1]], axis=1)
    M[u:, :-u] = np.eye((k-1)*u)
    return M


def first_mode(taps, proj):
    """Dominant real left eigenvector and a perpendicular vector in the action plane."""
    eig, vec = np.linalg.eig(taps.sum(0).T)
    j = np.argsort(eig.real)[-1]
    if abs(eig[j].imag)>1.e-8 or eig[j].real<=0 or np.max(np.delete(eig.real, j))>eig[j].real-1.e-5:
        raise ValueError("Requires a simple leading positive real feedback eigenvalue")
    u = vec[:, j].real.copy()
    u /= np.linalg.norm(u)
    if u[np.argmax(abs(u))] < 0:
        u *= -1
    if not np.allclose(proj @ u, u, atol=1.e-6):
        raise ValueError("Dominant command outside forcing plane")
    q = proj - np.outer(u, u)
    ev, b = np.linalg.eigh(q)
    if not (np.allclose(ev[:-1], 0., atol=1.e-6) and abs(ev[-1]-1)<1.e-6):
        raise ValueError("Expected a two-dimensional action plane")
    v = b[:, -1] - u * (u @ b[:, -1])
    v /= np.linalg.norm(v)
    return float(1./eig[j].real), u, v


def design(r, w, projection):
    """Sweep gain and intervene on the feedback matrix only, including an orthogonal sham."""
    R, W, P = (a.detach().cpu().double().numpy() for a in (r, w, projection))
    taps = lag_matrices(R, W, P)
    threshold, u, v = first_mode(taps, P)
    I = np.eye(len(u))
    maps = {}
    info = {}

    def add(name, gain, D=I):
        # Carry out the actual rollout in float32. Record effective coefficients
        # after rounding and recompute all pole diagnostics from these matrices.
        a = torch.tensor(D @ R, dtype=r.dtype)
        b = w * gain
        L = lag_matrices(a.numpy(), b.numpy(), P)
        dc = L.sum(0)
        ev = np.linalg.eigvals(companion(L))
        lead = ev[np.argmax(abs(ev))]
        maps[name] = (a, b)
        info[name] = dict(gain=float(gain), gain_ratio=float(gain/threshold),
                          response_change=float(np.linalg.norm(D-I)),
                          response=tensor_id(a), weight=tensor_id(b),
                          determinant=float(np.linalg.det(I-dc)), rho=float(abs(lead)),
                          lead_real=float(lead.real), lead_imag_abs=float(abs(lead.imag)),
                          one_sigma=float(np.linalg.svd(I-dc, compute_uv=False)[-1]),
                          dc_max_real=float(np.linalg.eigvals(dc).real.max()),
                          unstable_real=int(((ev.real>1+1.e-6)&(abs(ev.imag)<1.e-6)).sum()))

    add("zero", 0.)
    for name, g in (("base",1.), ("onehalf",1.5), ("double",2.)):
        add(name, g)
    for z in RATIOS:
        add(f"g{z}", threshold*z/100.)
    # Cross exogenous command gain and internal feedback independently.
    # Each pair of diagonal cells already appears in the sweep.
    add("low_out_high_return", .8*threshold, 1.5*I)
    add("high_out_low_return", 1.2*threshold, (2./3.)*I)
    # The same contraction applied to the leading command versus an orthogonal
    # direction. Both have the same Frobenius distance from the identity.
    for name, d in (("lead", u), ("perp", v)):
        add(name, 1.2*threshold, I-np.outer(d, d)/3.)
    add("none", 1.2*threshold, 0.*I)
    add("double_capped", 2., min(1., .9*threshold/2.)*I)
    summary = dict(threshold=threshold, leading=u.tolist(), orthogonal=v.tolist(),
                   taps=taps.tolist(), projector=P.tolist(), response=R.tolist(),
                   coefficients=W.tolist(), cases=info)
    return maps, summary


def control_step(t, y, prev, memory, r, w, proj):
    """All rows receive independent controller memories and physical observations."""
    if not t:
        return (torch.zeros_like(prev), torch.zeros_like(prev),
                (y, y.new_zeros(*y.shape, TAPS)))
    last, frames = memory
    delta = y-last-torch.bmm(prev, r)
    frames = torch.cat((frames[..., 1:],delta[..., None]), -1)
    q = torch.bmm(frames.flatten(2), w)
    a = -feedback(q, "forcing_span", {"forcing_span":proj})
    return a, q, (y, frames)


@torch.no_grad()
def simulate(pde, ops, x, fp, noise, maps, device, heartbeat=False):
    n, h = fp.shape[:2]
    count = len(maps)
    r, w = [torch.stack(ts).to(device) for ts in zip(*maps.values())]
    u = x.to(device).repeat(count, 1, 1, 1)
    reference = ops["arrays"][0]
    m = len(reference["coords"])
    if noise.shape != (n,h+1,m) or x.shape!=(n,1,64,64) or list(maps)[0]!="zero":
        raise ValueError("Unpaired experiment inputs")
    fp, noise = fp.to(device), noise.to(device)
    prev = u.new_zeros(count, n, 8)
    charge = u.new_zeros(len(u))
    cap = 100.*energy(u).clamp_min(1.)
    mem = None
    data = {}
    start = time.monotonic()
    for t in range(h):
        y, _ = pde.observe_sparse(u,m,noise_std=0.,sensor_coords=reference["coords"],
                                 noise_override=noise[:,t].repeat(count,1))
        prev, q, mem = control_step(t,y.view(count,n,m),prev,mem,r,w,ops["forcing_span"])
        a, q = prev.flatten(0,1), q.flatten(0,1)
        u = step(pde,u,a,fp[:,t].repeat(count,1))
        field, fee = energy(u), effort(a)
        cost = field+fee
        charge = charge+cost
        code = event_codes(y,None,None,a,u,charge)
        code[(code!=1)&~finite(q)] = 3
        metrics = dict(y=y, readout=q, action=a, field=field, effort=fee, cost=cost, cumulative=charge,
                       module=code, physical_flag=~finite(u)|~charge.isfinite()|(field>cap),
                       readout_flag=~finite(q)|(q.abs()>100).any(1), action_norm=a.norm(dim=1),
                       saturation=(a.abs()>=1.2-1.e-5).float().mean(1))
        for key, val in metrics.items():
            data.setdefault(key,[]).append(val)
        if heartbeat and t%50==0:
            if device=="cuda":
                torch.cuda.synchronize()
            print("step",t,round(time.monotonic()-start,3),flush=True)
    return {k:torch.stack(v,1).cpu() for k,v in data.items()}


def diagnostics(part, direction):
    a = part["action"].double()
    x = a @ torch.tensor(direction,dtype=a.dtype)
    clipped = (part["readout"].abs()>1.2).any(2)
    # A persistent signed mean over four control decisions and the first
    # time the command takes a large fraction of its maximum box norm.
    mag = x.abs()
    b = x.unfold(1,4,1).mean(-1).abs()
    at = signed_first(b>2.)
    return dict(action_sha256=tensor_id(part["action"]), first_readout=signed_first(part["readout_flag"]).tolist(),
                first_clip=signed_first(clipped).tolist(), first_large=signed_first(mag>2.).tolist(),
                first_lock=torch.where(at>0,at+3,at).tolist(),
                norm_by_start=list_finite(part["action_norm"].mean(1)),
                leading_mean=list_finite(x.mean(1)), leading_abs=list_finite(mag.mean(1)),
                leading_rms=list_finite(x.square().mean(1).sqrt()))


@torch.no_grad()
def run(out, *, env, ds, n, horizon, refine, method, device):
    name = _device(device)
    if method not in FILTERS or (ds,n,horizon) not in ((42,64,500),(202709,64,500)):
        raise ValueError("Requires one registered development cohort")
    w, source = build(env)
    x, fp, noise, seed = phase.inputs(env,ds,n,horizon,"development")
    paths = hashes(dict(initial=x,noise=noise,forcing=fp))
    pde, ops, geometry = phase.operators(env,0,refine,device)
    r = ops["arrays"][0]["response"].cpu()
    projection = ops["forcing_span"].cpu()
    maps, design_info = design(r,w[method],projection)
    if tensor_id(r)!=geometry["arrays"]["0"]["response"] or tensor_id(w[method])!=source["weights"][method]:
        raise ValueError("Changed coefficients")
    trace = simulate(pde,ops,x,fp,noise,maps,device,True)
    z = trace["field"][:n]
    common = dict(env=env,ds=ds,n=n,horizon=horizon,input_id=ident(paths),zero=tensor_id(z),dt=pde.dt,
                  substeps=pde.substeps,period=pde.dt*pde.substeps,device=device)
    bank = dict(**{k:v for k,v in common.items() if k!="zero"},pair_id=ident(common),
                eval_seed=seed,zero=z,offset=0)
    rows = {}
    for i,key in enumerate(maps):
        part = {k:v[n*i:(i+1)*n] for k,v in trace.items()}
        rows[key] = dict(**summarize(part,bank),**diagnostics(part,design_info["leading"]))
    atomic(out/"trace.pt",dict(trace=trace,inputs=paths,labels=list(maps)))
    return dict(common=common,rows=rows,device_name=name,design=design_info,geometry=geometry,
                inputs=paths,source=source,starts=[tensor_id(t) for t in x],evaluation_seed=seed)
